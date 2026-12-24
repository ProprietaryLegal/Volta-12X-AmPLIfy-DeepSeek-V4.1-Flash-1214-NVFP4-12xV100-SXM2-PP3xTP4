# Speed of the 1214 build, every cell

Written by `tools/speed_tables.py` from the bench file; do not edit by hand.

Conditions: DeepSeek-V4.1-Flash-1214, kit PP3KIT23-over-cut (175 rows, 2026-12-24), twelve V100-SXM2 32 GB at 185 W a card, no clock ceiling, memory clock 1,053 MHz on eight cards and stock 877.5 MHz on the first stage's four; greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell.

Columns: *writing* is a request's own output tokens over the time from its first to its last token; *sum* adds those rates over the requests of a cell; *reading* is all prompt tokens of the cell over the time to the last first token; *first tokens* run from the first request's to the last request's; *in turn*: the requests of this cell were read one after another and never all wrote at the same time, so it has no sum.

## One request

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 273.5 | 146.0 | 2,191 | 2,678 | 0.4 to 0.5 s |
| 8K | 307.6 | 146.1 | 6,348 | 6,669 | 1.2 to 1.3 s |
| 32K | 283.7 | 141.5 | 9,062 | 9,084 | 3.6 s |
| 64K | 309.8 | 142.2 | 9,543 | 9,532 | 6.9 s |
| 128K | 286.8 | 154.9 | 9,715 | 9,702 | 13.5 s |
| 256K | 252.0 | 147.7 | 9,442 | 9,457 | 27.7 to 27.8 s |

## 1K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 273.5 | 274 | 146.0 | 146 | 2,191 | 2,678 | 0.4 to 0.5 s |
| 2 | 253.5 to 266.8 | 520 | 139.0 to 142.8 | 282 | 2,862 | 2,734 | 0.5 to 0.7 s |
| 3 | 213.5 to 237.7 | 680 | 122.2 to 130.2 | 380 | 3,184 | 2,746 | 0.5 to 1.1 s |
| 4 | 152.7 to 182.7 | 664 | 92.7 to 98.2 | 383 | 2,154 | 2,312 | 0.5 to 1.9 s |
| 8 | 79.6 to 97.3 | 704 | 47.3 to 51.0 | 392 | 2,108 | 2,964 | 0.4 to 3.9 s |

## 8K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 307.6 | 308 | 146.1 | 146 | 6,348 | 6,669 | 1.2 to 1.3 s |
| 2 | 292.1 to 306.7 | 599 | 139.3 to 142.6 | 282 | 6,595 | 7,257 | 2.1 to 2.5 s |
| 3 | 250.6 to 273.1 | 785 | 125.2 to 130.5 | 383 | 7,488 | 7,529 | 2.9 to 3.3 s |
| 4 | 148.4 to 238.8 | 741 | 91.8 to 98.8 | 378 | 5,816 | 6,867 | 1.3 to 5.6 s |
| 8 | in turn | - | 43.7 to 63.6 | 398 | 4,488 | 4,569 | 1.3 to 14.6 s |

## 32K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 283.7 | 284 | 141.5 | 142 | 9,062 | 9,084 | 3.6 s |
| 2 | 231.0 to 276.7 | 508 | 125.4 to 138.5 | 264 | 9,025 | 9,057 | 6.0 to 7.3 s |
| 3 | 177.2 to 256.6 | 660 | 102.8 to 126.5 | 347 | 8,870 | 8,888 | 7.9 to 11.1 s |
| 4 | 134.0 to 220.0 | 709 | 75.8 to 99.0 | 353 | 8,631 | 8,670 | 9.9 to 15.2 s |
| 8 | in turn | - | 45.1 to 61.3 | 410 | 7,949 | 7,853 | 16.2 to 33.4 s |

## 64K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 309.8 | 310 | 142.2 | 142 | 9,543 | 9,532 | 6.9 s |
| 2 | 246.0 to 300.1 | 546 | 125.5 to 139.4 | 265 | 9,511 | 9,455 | 12.5 to 13.9 s |
| 3 | 185.6 to 280.4 | 708 | 103.6 to 129.3 | 353 | 9,270 | 9,289 | 17.9 to 21.2 s |
| 4 | 141.1 to 245.3 | 771 | 77.1 to 102.3 | 362 | 9,263 | 9,274 | 22.8 to 28.3 s |

## 128K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 286.8 | 287 | 154.9 | 155 | 9,715 | 9,702 | 13.5 s |
| 2 | 226.7 to 276.4 | 503 | 134.2 to 151.1 | 285 | 9,677 | 9,644 | 25.7 to 27.2 s |
| 3 | 171.9 to 257.7 | 652 | 109.9 to 141.4 | 381 | 9,618 | 9,624 | 37.5 to 40.9 s |
| 4 | 127.9 to 223.6 | 695 | 81.9 to 113.0 | 393 | 9,540 | 9,549 | 49.1 to 54.9 s |

## Before and after

**One chat**, kit of 20 December -> kit of 24 December:

| Context | Reading, tok/s | Writing code, tok/s | Writing prose, tok/s | First token, code prompt |
|---|---:|---:|---:|---:|
| 1K | 1,842 -> 2,191 (+18.9 %) | 207 -> 274 (+32.0 %) | 105 -> 146 (+39.3 %) | 0.56 -> 0.47 s |
| 8K | 4,851 -> 6,348 (+30.9 %) | 242 -> 308 (+27.2 %) | 107 -> 146 (+36.9 %) | 1.69 -> 1.29 s |
| 32K | 7,537 -> 9,062 (+20.2 %) | 219 -> 284 (+29.7 %) | 102 -> 142 (+38.5 %) | 4.35 -> 3.62 s |
| 64K | 8,166 -> 9,543 (+16.9 %) | 236 -> 310 (+31.0 %) | 103 -> 142 (+38.1 %) | 8.03 -> 6.87 s |
| 128K | 8,220 -> 9,715 (+18.2 %) | 214 -> 287 (+34.2 %) | 112 -> 155 (+37.8 %) | 15.95 -> 13.49 s |
| 256K | 7,838 -> 9,442 (+20.5 %) | 188 -> 252 (+33.9 %) | 106 -> 148 (+38.9 %) | 33.45 -> 27.76 s |

**Several chats at once, 128K tokens each**:

| Chats | Code: sum, tok/s | Prose: sum, tok/s | Last first token |
|---|---:|---:|---:|
| 1 | 214 -> 287 (+34.2 %) | 112 -> 155 (+37.8 %) | 16.0 -> 13.5 s |
| 2 | 414 -> 503 (+21.6 %) | 220 -> 285 (+29.4 %) | 31.6 -> 27.2 s |
| 3 | 488 -> 652 (+33.4 %) | 264 -> 381 (+44.2 %) | 47.6 -> 40.9 s |
| 4 | 484 -> 695 (+43.6 %) | 263 -> 393 (+49.4 %) | 63.6 -> 54.9 s |
