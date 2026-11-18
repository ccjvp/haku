use crate::io::{IO, Location};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::{io::ErrorKind, str};
use tokio::sync::Mutex;

#[derive(Serialize, Deserialize)]
pub struct WalDoc {
    pub id: u64,
    pub text: String,
    #[serde(flatten)]
    pub fields: serde_json::Map<String, serde_json::Value>,
}

pub async fn read_doc(io: &IO, loc: &Location) -> Result<WalDoc> {
    let bytes = io.get_uncached(loc).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

pub async fn read_document(io: &IO, wal_loc: &Location, id: u64) -> Result<WalDoc> {
    let loc = wal_loc.join(&id.to_string())?;
    read_doc(io, &loc).await
}

pub async fn read_sequence(io: &IO, wal_loc: &Location, name: &str) -> Result<u64> {
    let loc = wal_loc.join(name)?;
    let bytes = match io.get_uncached(&loc).await {
        Ok(bytes) => bytes,
        Err(error) => match error.downcast_ref::<tokio::io::Error>() {
            Some(io_error) if io_error.kind() == ErrorKind::NotFound => return Ok(0),
            _ => return Err(error),
        },
    };

    Ok(str::from_utf8(&bytes)?.trim().parse()?)
}

pub async fn write_sequence(io: &IO, wal_loc: &Location, name: &str, sequence: u64) -> Result<()> {
    let loc = wal_loc.join(name)?;
    let s = sequence.to_string();
    let bytes = s.as_bytes();

    io.write_atomic(&loc, bytes).await
}

pub async fn append(io: &IO, wal_loc: &Location, docs: &[WalDoc]) -> Result<()> {
    static APPEND_LOCK: Mutex<()> = Mutex::const_new(());
    let _guard = APPEND_LOCK.lock().await;
    let mut next_id = read_sequence(io, wal_loc, "next_id").await?;

    for doc in docs {
        let bytes = serde_json::to_vec(&doc)?;
        let doc_loc = wal_loc.join(&next_id.to_string())?;
        io.write(&doc_loc, &bytes).await?;

        next_id = match next_id.checked_add(1) {
            Some(id) => id,
            None => bail!("WAL document id overflow"),
        };
    }

    write_sequence(io, wal_loc, "next_id", next_id).await?;

    Ok(())
}
