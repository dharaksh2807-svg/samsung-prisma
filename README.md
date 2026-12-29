# RegulaStream · Streaming RAG prototype

RegulaStream explores whether a support assistant can start retrieving relevant passages while a transcript is still arriving. This repository preserves the Samsung PRISM Theme 4 hackathon prototype.

The FastAPI backend receives incremental text through WebSockets, starts retrieval on eligible chunks, and updates session evidence as later context arrives. The React frontend displays the evolving answer and pipeline events. Retrieval uses the bundled sample corpus, with BM25 and an optional dense provider.

## Run locally

```sh
docker compose up --build
```

The frontend is at [http://localhost:5173](http://localhost:5173) and the backend listens on port 8000. To run the repository's replay harness:

```sh
python3 benchmark/replay.py
```

## Evidence and limits

[Architecture brief](System_Architecture_Brief.md) · [Benchmark report](Benchmarking_Evaluation_Report.md) · [Telemetry schema](telemetry_schema.json) · [Replay harness](benchmark/replay.py)

The archived report describes **20 simulated multi-turn sessions**. Its results are source-reported and scoped to that replay. A citation marker that resolves to the bundled corpus does not by itself establish that the cited passage supports every generated claim. The prototype's production latency, generalization to other corpora and external evaluation remain unverified.
