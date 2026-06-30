# A-CPIDE Module Map

| Module | Name | Path | API |
|--------|------|------|-----|
| M1 | Face Detection Engine | `modules/face/engine.py` | Via `/discover` |
| M2 | Face Quality Engine | `modules/face/engine.py` | Via `/discover` |
| M3 | Face Embedding Engine | `modules/face/engine.py` | Via `/discover` |
| M4 | Vector Database | `modules/vector_db/store.py` | `/index/*` |
| M5 | Public Profile Collector | `modules/profile_collector/collector.py` | `/index/{platform}/{username}` |
| M6 | Face Retrieval Engine | `core/pipeline/orchestrator.py` | Via `/discover` |
| M7 | Username Correlation | `modules/correlation/username.py` | Via `/discover` |
| M8 | Bio Correlation | `modules/correlation/bio.py` | Via `/discover` |
| M9 | Profile Image Correlation | `modules/correlation/profile_image.py` | Via `/discover` |
| M10 | Linguistic Correlation | `modules/correlation/linguistic.py` | EFL-DSS integration |
| M11 | Temporal Analysis | `modules/correlation/temporal.py` | Via `/discover` |
| M12 | Multi-Signal Correlation | `modules/fusion/engine.py` | Via `/discover` |
| M13 | Explainable Decision Engine | `modules/fusion/engine.py` | Via `/discover` |
| M14 | Ranking Engine | `modules/fusion/engine.py` | Via `/discover` |
| M15 | Investigator Dashboard | External UI | Consumes REST JSON |
| M16 | Audit System | `modules/audit/system.py` | `/audit` |
| M17 | Performance | Config + Qdrant ANN | `<3s target` |

## Extensibility

Add a new platform collector:

```python
class InstagramCollector:
    platform = Platform.INSTAGRAM
    def collect(self, username: str) -> PublicProfile | None: ...
```

Register in `PublicProfileCollector.register()`.

Add correlation signal: extend `MultiSignalCorrelationEngine.fuse()` with new weight in `settings.py`.
