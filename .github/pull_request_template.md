## Checklist

- [ ] Schema change? `pg_pinecone--<prev>--<new>.sql` updated and `scripts/upgrade-drill.sh` passes
- [ ] Touched a `#[pg_extern]`? Its C symbol and call shape stay until the script drops it (docs/contributing.md, Rules)
