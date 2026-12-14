# Song-to-song recommendation with Spotify audio features

28,356 tracks from 471 curated playlists; a seed's relevant songs are the other songs of its playlist(s) (mean 89 per test seed). 3,000 validation seeds choose the audio weight; 25,355 test seeds. Encoder: BAAI/bge-small-en-v1.5. 25,174 tracks (89%) get at least one mood word (mean 3.0).

| Variant | weights | PRECISION@10 | RECALL@10 | NDCG@10 | RECALL@20 | NDCG@20 | HIT RATE@10 |
|---|---|---|---|---|---|---|---|
| Popularity | popularity=1 | 0.0110 | 0.0010 | 0.0097 | 0.0021 | 0.0112 | 0.0420 |
| Text (deployed: title, artist, genre) | deployed=1 | 0.2064 | 0.0288 | 0.2307 | 0.0465 | 0.1955 | 0.6984 |
| Text (plain: title, artist, album) | plain=1 | 0.1362 | 0.0196 | 0.1607 | 0.0283 | 0.1257 | 0.4852 |
| Audio features only | audio=1 | 0.0273 | 0.0034 | 0.0285 | 0.0061 | 0.0267 | 0.1987 |
| Plain text + mood words | plain_mood=1 | 0.1161 | 0.0166 | 0.1367 | 0.0240 | 0.1075 | 0.4526 |
| Plain text + audio | plain=1, audio=0.05 | 0.1449 | 0.0206 | 0.1699 | 0.0302 | 0.1342 | 0.5174 |
| Deployed text + audio | deployed=1, audio=0.05 | 0.2256 | 0.0311 | 0.2488 | 0.0509 | 0.2135 | 0.7385 |

Wilcoxon signed-rank on per-seed NDCG@20:

- plain + audio vs plain: p = 1.7e-309
- plain + mood words vs plain: p = 1.8e-229
- deployed + audio vs deployed: p = 0.0e+00

Genre and subgenre are labels of the playlist a track was taken from, so the deployed text partly sees the answer; plain text vs plain text + audio is the clean comparison.
