# Attribution for WideSeek linguistic data

`glosses.json.gz` contains selected short senses and single-character conversions derived
from CC-CEDICT. `frequency.json.gz` contains counts computed from its English definitions.
Credit belongs to the CC-CEDICT community and MDBG, building on CEDICT by Paul Andrew
Denisowski (1997–1998). [CC-CEDICT project](https://cc-cedict.org/wiki/) · [MDBG distribution](https://www.mdbg.net/chinese/dictionary?page=cc-cedict)

`topics.json.gz` contains statistics computed from English and Chinese Wikipedia articles
by their respective contributors. Each entry in `sources.json` names the article, its
language and revision ID. The permalink `https://{lang}.wikipedia.org/wiki/Special:PermanentLink/{revid}`
identifies the revision, with contributor credits available through the article history.
WideSeek stripped markup, normalized scripts, segmented text and computed per-class
term weights. The accompanying character normalization comes from CC-CEDICT.

The input snapshots and these derived data files are provided under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
The project's MIT software license covers WideSeek's code.
