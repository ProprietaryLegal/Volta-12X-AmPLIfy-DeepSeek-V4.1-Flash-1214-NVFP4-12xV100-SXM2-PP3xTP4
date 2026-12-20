# Speed of the 1214 build, every cell

Written by `tools/speed_tables.py` from the bench file; do not edit by hand.

Conditions: DeepSeek-V4.1-Flash-1214, kit PP3KIT23-over-cut (92 rows, 2026-12-20), twelve V100-SXM2 32 GB at 185 W a card, no clock ceiling, memory clock 1,053 MHz on the middle stage's four cards and stock 877.5 MHz on the other eight; greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell.

Columns: *writing* is a request's own output tokens over the time from its first to its last token; *sum* adds those rates over the requests of a cell; *reading* is all prompt tokens of the cell over the time to the last first token; *first tokens* run from the first request's to the last request's.

## One request

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 207.2 | 104.8 | 1,842 | 2,009 | 0.5 to 0.6 s |
| 8K | 241.9 | 106.7 | 4,851 | 5,044 | 1.6 to 1.7 s |
| 32K | 218.8 | 102.2 | 7,537 | 7,611 | 4.3 s |
| 64K | 236.4 | 103.0 | 8,166 | 8,149 | 8.0 s |
| 128K | 213.7 | 112.4 | 8,220 | 8,208 | 15.9 to 16.0 s |
| 256K | 188.2 | 106.3 | 7,838 | 7,800 | 33.4 to 33.6 s |

## 1K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 207.2 | 207 | 104.8 | 105 | 1,842 | 2,009 | 0.5 to 0.6 s |
| 2 | 185.8 to 204.5 | 390 | 101.4 to 104.1 | 206 | 1,936 | 2,623 | 0.5 to 1.1 s |
| 3 | 150.1 to 164.5 | 473 | 79.1 to 83.6 | 244 | 2,649 | 2,442 | 0.5 to 1.3 s |
| 4 | 107.6 to 123.9 | 460 | 58.6 to 62.8 | 242 | 2,165 | 2,250 | 0.5 to 1.9 s |
| 8 | 53.0 to 64.3 | 461 | 29.3 to 31.9 | 242 | 1,761 | 1,985 | 0.5 to 4.6 s |

## 8K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 241.9 | 242 | 106.7 | 107 | 4,851 | 5,044 | 1.6 to 1.7 s |
| 2 | 228.7 to 240.0 | 469 | 103.4 to 105.7 | 209 | 5,770 | 5,804 | 2.6 to 2.8 s |
| 3 | 176.9 to 191.3 | 552 | 82.0 to 85.0 | 250 | 5,978 | 6,066 | 3.6 to 4.1 s |
| 4 | 131.1 to 143.2 | 548 | 61.1 to 63.6 | 249 | 6,136 | 6,140 | 4.7 to 5.3 s |

## 32K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 218.8 | 219 | 102.2 | 102 | 7,537 | 7,611 | 4.3 s |
| 2 | 206.2 to 216.2 | 422 | 99.1 to 101.3 | 200 | 8,003 | 8,010 | 7.9 to 8.2 s |
| 3 | 160.8 to 173.0 | 500 | 78.5 to 81.3 | 240 | 8,054 | 8,060 | 11.7 to 12.2 s |
| 4 | 119.3 to 129.4 | 497 | 58.6 to 60.9 | 239 | 8,133 | 8,146 | 15.4 to 16.1 s |

## 64K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 236.4 | 236 | 103.0 | 103 | 8,166 | 8,149 | 8.0 s |
| 2 | 222.0 to 233.6 | 456 | 99.5 to 101.9 | 201 | 8,301 | 8,341 | 15.5 to 15.8 s |
| 3 | 171.8 to 186.8 | 537 | 79.0 to 82.0 | 241 | 8,339 | 8,287 | 23.1 to 23.7 s |
| 4 | 127.3 to 139.6 | 533 | 58.9 to 61.4 | 241 | 8,374 | 8,360 | 30.6 to 31.4 s |
| 8 | 62.7 to 69.8 | 529 | 29.2 to 30.7 | 239 | 8,447 | 8,493 | 60.0 to 62.0 s |

## 128K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 213.7 | 214 | 112.4 | 112 | 8,220 | 8,208 | 15.9 to 16.0 s |
| 2 | 201.3 to 212.5 | 414 | 108.6 to 111.7 | 220 | 8,292 | 8,282 | 31.3 to 31.6 s |
| 3 | 156.0 to 169.6 | 488 | 86.1 to 90.1 | 264 | 8,259 | 8,307 | 46.8 to 47.6 s |
| 4 | 115.6 to 126.7 | 484 | 64.1 to 67.4 | 263 | 8,306 | 8,245 | 62.3 to 63.6 s |
| 8 | 56.9 to 63.4 | 481 | 31.7 to 33.6 | 261 | 8,332 | 8,352 | 123.6 to 125.8 s |
