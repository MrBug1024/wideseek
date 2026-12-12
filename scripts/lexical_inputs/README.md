# Lexical resource inputs

`cedict.zip` contains the MDBG CC-CEDICT distribution dated 2026-12-09T22:18:37Z.
`articles.json.gz` contains the wikitext of the encyclopedia revisions that describe the
resource classes and provider. The label on each reference article identifies its class.
The algorithm computes the feature weights from those articles. The source text does not
contain WideSeek relevance judgments.

Both snapshots are included so an upstream edit or archive rotation cannot change a rebuild.
To rebuild in a clean checkout, install the locked dependencies and run

```sh
uv run python scripts/build_lexical_resources.py scripts/lexical_inputs wideseek/linguistic_data
```

To inspect the original sources, download the [MDBG distribution](https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.zip).
For each `lang` and `revid` in [sources.json](../../wideseek/linguistic_data/sources.json),
request `https://{lang}.wikipedia.org/w/api.php` with `action=query`, `revids={revid}`,
`prop=revisions`, `rvprop=ids|content`, `rvslots=main`, `format=json` and `formatversion=2`.
Read `query.pages[0].revisions[0].slots.main.content` for the original wikitext.
The manifest identifies both snapshots by SHA-256. The runtime wheel contains only the
derived data, attribution and manifest. [Attribution and terms](../../wideseek/linguistic_data/NOTICE.md)
