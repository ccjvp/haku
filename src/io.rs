use crate::args::Args;
use anyhow::{Result, anyhow, bail};
use hyper::Uri;
use hyper::body::{Bytes, HttpBody};
use hyper::client::HttpConnector;
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::{path::PathBuf, time::Instant};
use tokio::io::{self, AsyncReadExt, AsyncSeekExt};
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;
use tokio::sync::watch::Sender;
use tokio::{fs, sync::watch};

type Client = hyper::Client<HttpsConnector<HttpConnector>>;

type FetchState = Option<Result<Bytes, String>>;

type InFlight = HashMap<u64, Sender<FetchState>>;

#[derive(Clone, Debug)]
pub enum Location {
    File(PathBuf),
    Uri(Uri),
}

impl Location {
    pub fn from_str(value: &str) -> Result<Self> {
        if value.starts_with("http://") || value.starts_with("https://") {
            Ok(Self::Uri(Uri::from_str(value)?))
        } else {
            Ok(Self::File(PathBuf::from(value)))
        }
    }

    pub fn join(&self, path: &str) -> Result<Self> {
        match self {
            Self::File(base) => Ok(Self::File(base.join(path))),
            Self::Uri(base) => {
                let scheme = match base.scheme() {
                    Some(s) => s,
                    None => bail!("cannot join URI without scheme"),
                };

                let authority = match base.authority() {
                    Some(s) => s,
                    None => bail!("cannot join URI without authority"),
                };

                let path_and_query = if path.starts_with('/') {
                    path.to_owned()
                } else {
                    let base_path = base.path();
                    let separator = if base_path.ends_with('/') { "" } else { "/" };
                    format!("{base_path}{separator}{path}")
                };

                let mut joined = format!("{scheme}://{authority}{path_and_query}");
                if let Some(scheme) = base.scheme_str() {
                    joined = format!("{scheme}://{authority}{path_and_query}");
                }

                Ok(Self::Uri(Uri::from_str(&joined)?))
            }
        }
    }
}

pub struct IO {
    in_flight: Mutex<InFlight>,
    cache_dir: PathBuf,
    cache_enabled: bool,
    http_client: Client,
    http_limit: Arc<Semaphore>,
    http_runtime: Option<Runtime>,
}

impl IO {
    pub fn new(args: &Args) -> Self {
        // https://duckdb.org/2026/07/31/asynchronous-io
        let workers = match std::thread::available_parallelism() {
            Ok(n) => n.get().saturating_mul(4).clamp(2, 256),
            Err(_) => 8,
        };

        let http_runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .enable_all()
            .build()
            .expect("failed to build HTTP runtime");

        let http_client: Client = hyper::Client::builder().build(
            HttpsConnectorBuilder::new()
                .with_webpki_roots()
                .https_or_http()
                .enable_http1()
                .enable_http2()
                .build(),
        );

        Self {
            in_flight: Mutex::new(HashMap::new()),
            cache_dir: match &args.cache_dir {
                Location::File(path) => path.clone(),
                Location::Uri(_) => panic!("cache directory must be a file path"),
            },
            cache_enabled: !args.no_cache,
            http_client,
            http_limit: Arc::new(tokio::sync::Semaphore::new(args.max_http_requests)),
            http_runtime: Some(http_runtime),
        }
    }

    pub async fn get(&self, location: &Location) -> Result<Bytes> {
        self.get_range(location, 0, None, self.cache_enabled).await
    }

    pub async fn get_uncached(&self, location: &Location) -> Result<Bytes> {
        self.get_range(location, 0, None, false).await
    }

    pub async fn get_dir(&self, location: &Location) -> Result<fs::ReadDir> {
        match location {
            Location::File(path) => Ok(fs::read_dir(path).await?),
            Location::Uri(_) => bail!("directory listing is not supported for URI locations"),
        }
    }

    pub async fn get_range(
        &self,
        location: &Location,
        start: usize,
        limit: Option<usize>,
        use_cache: bool,
    ) -> Result<Bytes> {
        let end = match limit {
            Some(limit) => match start.checked_add(limit) {
                Some(end) => Some(end),
                None => bail!("requested range end overflows usize"),
            },
            None => None,
        };

        let id = match end {
            Some(end) => range_id(location, start, end),
            None => file_id(location),
        };

        let (sender, receiver) = {
            let mut in_flight = self.in_flight.lock().unwrap();

            match in_flight.get(&id) {
                Some(sender) => (None, Some(sender.subscribe())),
                None => {
                    let (sender, _) = watch::channel(None);
                    in_flight.insert(id, sender.clone());
                    (Some(sender), None)
                }
            }
        };

        if let Some(mut receiver) = receiver {
            while receiver.borrow().is_none() {
                receiver.changed().await?;
            }

            return match receiver.borrow().as_ref().unwrap() {
                Ok(bytes) => Ok(bytes.clone()),
                Err(error) => bail!("{error}"),
            };
        }

        let sender = sender.unwrap();

        let result = if let Location::File(path) = location {
            self.read_file(path, start, limit).await
        } else if use_cache {
            let cache_path = self.cache_path(id);

            match fs::try_exists(&cache_path).await {
                Ok(true) => self.read_file(&cache_path, 0, None).await,
                Ok(false) => {
                    let range = end.map(|end| start..end);
                    self.fetch_and_cache(id, location, range).await
                }
                Err(error) => Err(error.into()),
            }
        } else {
            let range = end.map(|end| start..end);
            self.fetch_and_cache(id, location, range).await
        };

        let response = result
            .as_ref()
            .map(|bytes| bytes.clone())
            .map_err(ToString::to_string);

        sender.send_replace(Some(response.clone()));
        self.in_flight.lock().unwrap().remove(&id);

        result
    }

    async fn read_file(
        &self,
        path: &std::path::Path,
        start: usize,
        limit: Option<usize>,
    ) -> anyhow::Result<Bytes> {
        let mut file = fs::File::open(path).await?;

        let starts_after_beginning = start != 0;
        if starts_after_beginning {
            file.seek(io::SeekFrom::Start(start as u64)).await?;
        }

        let mut bytes = vec![];
        let read_result = match limit {
            Some(limit) => {
                let mut take = file.take(limit as u64);
                take.read_to_end(&mut bytes).await
            }
            None => file.read_to_end(&mut bytes).await,
        };

        if let Err(error) = read_result {
            return Err(error.into());
        }

        if limit.is_some_and(|limit| bytes.len() != limit) {
            bail!("range exceeds file length");
        }
        Ok(Bytes::from(bytes))
    }

    async fn fetch_and_cache(
        &self,
        id: u64,
        location: &Location,
        range: Option<Range<usize>>,
    ) -> anyhow::Result<Bytes> {
        let bytes = self.fetch(location, range).await?;
        if self.cache_enabled {
            self.write_file_cache(id, &bytes).await?;
        }
        Ok(bytes)
    }

    async fn fetch(
        &self,
        location: &Location,
        range: Option<Range<usize>>,
    ) -> anyhow::Result<Bytes> {
        let started_at = Instant::now();

        if range.as_ref().is_some_and(|range| range.is_empty()) {
            return Ok(Bytes::new());
        }

        let Location::Uri(uri) = location else {
            unreachable!()
        };

        let request_uri = uri.clone();
        let client = self.http_client.clone();
        let http_limit = self.http_limit.clone();

        let request = self.http_runtime.as_ref().unwrap().spawn(async move {
            let _permit = http_limit.acquire_owned().await?;
            let mut builder = hyper::Request::get(request_uri);
            if let Some(range) = range.as_ref() {
                let end = range.end.saturating_sub(1);
                let range = format!("bytes={}-{}", range.start, end);

                builder = builder.header("Range", range);
            }

            let request = builder.body(hyper::Body::empty())?;
            let response = client.request(request).await?;
            if !response.status().is_success() {
                bail!("HTTP request failed: {}", response.status());
            }

            if let Some(expected_range) = range.as_ref() {
                if response.status() != hyper::StatusCode::PARTIAL_CONTENT {
                    bail!(
                        "HTTP range request returned status {}, expected 206 Partial Content",
                        response.status()
                    );
                }

                let content_range = response
                    .headers()
                    .get(hyper::header::CONTENT_RANGE)
                    .ok_or_else(|| anyhow!("HTTP range response is missing Content-Range"))?
                    .to_str()?;

                validate_content_range(content_range, expected_range)?;
            }

            let mut body = response.into_body();
            let mut bytes = vec![];
            while let Some(chunk) = body.data().await {
                let chunk = chunk?;
                let new_length = bytes.len().checked_add(chunk.len());

                match new_length {
                    Some(_) => bytes.extend_from_slice(&chunk),
                    None => bail!("HTTP response length overflow"),
                }
            }

            if let Some(expected_range) = range.as_ref() {
                let expected_length = expected_range.end - expected_range.start;
                if bytes.len() != expected_length {
                    bail!(
                        "HTTP range response body has {} bytes, expected {}",
                        bytes.len(),
                        expected_length
                    );
                }
            }

            Ok::<_, anyhow::Error>(bytes)
        });

        let bytes = request.await??;
        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        tracing::info!(uri = %uri, bytes = bytes.len(), elapsed_ms, "Fetched");
        Ok(Bytes::from(bytes))
    }

    async fn write_file_cache(&self, id: u64, b: &[u8]) -> anyhow::Result<()> {
        fs::write(self.cache_path(id), b).await?;

        Ok(())
    }

    fn cache_path(&self, id: u64) -> PathBuf {
        self.cache_dir.join(format!("{id:016x}"))
    }

    pub async fn write(&self, location: &Location, b: &[u8]) -> anyhow::Result<()> {
        if let Location::Uri(path) = location {
            let client = self.http_client.clone();
            let http_limit = self.http_limit.clone();
            let url = path.clone();
            let body = b.to_vec();

            self.http_runtime
                .as_ref()
                .unwrap()
                .spawn(async move {
                    let _permit = http_limit.acquire_owned().await?;
                    let body = hyper::Body::from(body);
                    let request = hyper::Request::put(url).body(body)?;
                    let response = client.request(request).await?;
                    if !response.status().is_success() {
                        bail!("HTTP request failed: {}", response.status());
                    }

                    Ok::<_, anyhow::Error>(())
                })
                .await??;

            Ok(())
        } else {
            let Location::File(path) = location else {
                unreachable!()
            };

            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).await?;
            }

            tokio::fs::write(path, b).await?;

            Ok(())
        }
    }

    pub async fn write_atomic(&self, location: &Location, b: &[u8]) -> anyhow::Result<()> {
        let Location::File(path) = location else {
            bail!("only files can be atomically written");
        };

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).await?;
        }

        let mut temp_path = path.clone();
        temp_path.as_mut_os_string().push(".tmp");

        fs::write(&temp_path, b).await?;
        fs::rename(temp_path, path).await?;
        Ok(())
    }
}

impl Drop for IO {
    fn drop(&mut self) {
        if let Some(runtime) = self.http_runtime.take() {
            runtime.shutdown_background();
        }
    }
}

fn validate_content_range(value: &str, expected: &Range<usize>) -> anyhow::Result<()> {
    let (unit, value) = value
        .split_once(' ')
        .ok_or(anyhow!("invalid Content-Range header"))?;

    if !unit.eq_ignore_ascii_case("bytes") {
        bail!("unsupported Content-Range unit: {unit}");
    }

    let (bounds, total) = value
        .split_once('/')
        .ok_or_else(|| anyhow!("invalid Content-Range header"))?;

    let (start, end) = bounds
        .split_once('-')
        .ok_or_else(|| anyhow!("invalid Content-Range header"))?;

    let start = start.parse::<usize>()?;
    let end = end.parse::<usize>()?;

    if total != "*" {
        let total = total.parse::<usize>()?;
        if total <= end {
            bail!("invalid Content-Range total length");
        }
    }

    let expected_end = expected.end - 1;
    if start != expected.start || end != expected_end {
        bail!(
            "HTTP Content-Range is bytes {}-{}, expected bytes {}-{}",
            start,
            end,
            expected.start,
            expected_end
        );
    }

    Ok(())
}

fn file_id(location: &Location) -> u64 {
    let mut h = DefaultHasher::new();

    hash_location(location, &mut h);
    h.finish()
}

fn range_id(location: &Location, a: usize, b: usize) -> u64 {
    let mut h = DefaultHasher::new();

    hash_location(location, &mut h);
    a.hash(&mut h);
    b.hash(&mut h);
    h.finish()
}

fn hash_location(location: &Location, h: &mut DefaultHasher) {
    match location {
        Location::File(path) => {
            path.hash(h);
        }
        Location::Uri(uri) => {
            uri.hash(h);
        }
    }
}
