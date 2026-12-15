Experimental BM25 full-text indexing inspired by DuckDB’s adaptive radix trees and Lucene’s BlockTree term dictionary.

## Quickstart

Requires Rust and curl. From the repository root, start haku:

```sh
cargo run --release
```

Once the server is listening on `http://127.0.0.1:3001`, open another terminal and upload one document, then request an index update:

```sh
curl -X POST http://127.0.0.1:3001/ \
  -H 'Content-Type: application/json' \
  -d '{"upsert_rows":[{"id":1,"text":"The quick brown fox jumps over the lazy dog."}]}'
curl -X POST http://127.0.0.1:3001/update
```

The update runs in the background. Once it finishes, restart the server to load the updated index. Then search for the document:

```sh
curl 'http://127.0.0.1:3001/query?q=fox'
```
