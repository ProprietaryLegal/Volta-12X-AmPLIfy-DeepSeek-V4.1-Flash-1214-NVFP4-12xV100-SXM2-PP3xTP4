# Speed of the 1214 build, every cell

Written by `tools/speed_tables.py` from the bench file; do not edit by hand.

Conditions: DeepSeek-V4.1-Flash-1214, kit PP3KIT23-over-cut, twelve V100-SXM2 32 GB at 190 W a card, no clock ceiling; greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell.

Columns: *writing* is a request's own output tokens over the time from its first to its last token; *sum* adds those rates over the requests of a cell; *reading* is all prompt tokens of the cell over the time to the last first token; *first tokens* run from the first request's to the last request's.

## One request

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 194.7 | 98.6 | 1,786 | 1,925 | 0.5 to 0.6 s |
| 8K | 227.2 | 100.3 | 4,740 | 4,842 | 1.7 s |
| 32K | 204.8 | 96.1 | 6,930 | 6,918 | 4.7 s |
| 64K | 222.0 | 97.0 | 7,366 | 7,330 | 8.9 s |
| 128K | 201.1 | 106.1 | 7,375 | 7,341 | 17.8 to 17.9 s |
| 256K | 174.3 | 98.2 | 7,034 | 7,007 | 37.3 to 37.4 s |

## 1K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 194.7 | 195 | 98.6 | 99 | 1,786 | 1,925 | 0.5 to 0.6 s |
| 2 | 184.6 to 192.6 | 377 | 95.4 to 97.5 | 193 | 2,599 | 2,657 | 0.5 to 0.8 s |
| 3 | 141.7 to 160.6 | 455 | 77.9 to 81.6 | 239 | 2,098 | 2,567 | 0.6 to 1.5 s |
| 4 | 105.8 to 121.2 | 450 | 57.6 to 61.4 | 237 | 2,162 | 2,233 | 0.6 to 1.9 s |

## 8K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 227.2 | 227 | 100.3 | 100 | 4,740 | 4,842 | 1.7 s |
| 2 | 214.6 to 224.6 | 439 | 96.9 to 99.0 | 196 | 5,479 | 5,502 | 2.8 to 3.0 s |
| 3 | 173.2 to 187.0 | 540 | 80.2 to 83.1 | 245 | 5,677 | 5,752 | 3.8 to 4.3 s |
| 4 | 128.5 to 140.2 | 537 | 59.8 to 62.2 | 244 | 5,837 | 5,828 | 4.9 to 5.6 s |

## 32K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 204.8 | 205 | 96.1 | 96 | 6,930 | 6,918 | 4.7 s |
| 2 | 194.1 to 202.6 | 397 | 93.0 to 95.0 | 188 | 7,248 | 7,242 | 8.8 to 9.1 s |
| 3 | 157.0 to 169.0 | 489 | 76.7 to 79.5 | 234 | 7,325 | 7,312 | 12.9 to 13.4 s |
| 4 | 116.8 to 126.7 | 487 | 57.3 to 59.6 | 234 | 7,379 | 7,387 | 17.0 to 17.8 s |

## 64K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 222.0 | 222 | 97.0 | 97 | 7,366 | 7,330 | 8.9 s |
| 2 | 208.8 to 219.9 | 429 | 93.6 to 95.7 | 189 | 7,492 | 7,492 | 17.2 to 17.5 s |
| 3 | 167.8 to 182.4 | 525 | 77.2 to 80.2 | 236 | 7,556 | 7,543 | 25.5 to 26.1 s |
| 4 | 124.6 to 136.7 | 522 | 57.6 to 60.1 | 235 | 7,552 | 7,566 | 33.9 to 34.7 s |

## 128K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 201.1 | 201 | 106.1 | 106 | 7,375 | 7,341 | 17.8 to 17.9 s |
| 2 | 188.5 to 198.3 | 387 | 101.5 to 104.2 | 206 | 7,435 | 7,420 | 35.0 to 35.3 s |
| 3 | 151.4 to 164.6 | 474 | 83.6 to 87.4 | 256 | 7,466 | 7,464 | 52.1 to 52.7 s |
| 4 | 112.5 to 123.4 | 471 | 62.3 to 65.5 | 256 | 7,480 | 7,477 | 69.3 to 70.1 s |
