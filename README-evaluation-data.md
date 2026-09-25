# TDK Evaluation Set — Source Provenance

This document traces each text in the held-out Turkish perplexity evaluation
set (`tdk_2026.jsonl`, 20 articles, ~38.9k words / ~91k tokens with the
Gemma-4 tokenizer) back to its original publication in *Türk Dili*, the
monthly literary/linguistic journal published by the Turkish Language
Association (TDK — Türk Dil Kurumu).

## Why this set exists

The set was built to be **contamination-free**: printed-magazine content
that is not indexed on the open web should not appear in large web-scraped
pretraining corpora (CommonCrawl, OSCAR, CulturaX, etc.), so it lets us
measure genuine generalization to Turkish rather than memorization of
web-crawled text. The working assumption was that all articles came from
2026 issues of *Türk Dili*, i.e. after a typical ~2024 pretraining cutoff.

## Method

Each entry's title and author were matched against the official table of
contents published by TDK for each 2026 issue of *Türk Dili*
(tdk.gov.tr), and, where an exact title match could not be found in a 2026
issue, against TDK's own PDF archive (tdk.gov.tr/wp-content/uploads/...),
whose upload path encodes the original publication month.

## Confirmed matches (12 of 20)

| # | source file | Title | Author | Issue |
|---|---|---|---|---|
| 1 | `9.txt` | Selim İleri: Modernist, Hafıza, Merhamet | Necip Tosun | *Türk Dili*, No. 889, January 2026 (Selim İleri special issue) |
| 2 | `10.txt` | Tanıdığım Selim İleri | Özge Şahin | No. 889, January 2026 |
| 3 | `11.txt` | Bireysel Cinnete Kaçabilme İhtimali | Canan Olpak Koç | No. 889, January 2026 |
| 4 | `6.txt` | Vefatının 40. Yılında Mehmet Kaplan'ı Hatırlamak | Abdullah Uçman | No. 890, February 2026 |
| 5 | `5.txt` | Sarı Leblebi Yiyerek Zayıflamak Olur mu? | Mustafa Çiftci | No. 890, February 2026 |
| 6 | `7.txt` | Kırlangıç Kahvesi | Salim Nizam | No. 890, February 2026 |
| 7 | `8.txt` | Tebessüm ile Kahkaha | Zeynep Sati Yalçın | No. 890, February 2026 |
| 8 | `222.txt` | Diriliş Yılları | Mustafa Kirenci | No. 890, February 2026 |
| 9 | `1.txt` | Günlük Üç Yüz Kelimeyle mi Konuşuyoruz? | Gülüzar Yücel | April 2026 |
| 10 | `2.txt` | Kimse Bir Şey Bilmiyor, Herkes Her Şeyi Biliyordu | Ayşe Ünüvar | April 2026 |
| 11 | `3.txt` | Han'ın Arka Kapıları | Sibel Oğuz | April 2026 |
| 12 | `4.txt` | Tabiat Günlüğü: Büyü İçinde Yuvarlanıyor İlkyaz | İsmail Karakurt | April 2026 |

Note: TDK's own site lists "Sayı: 891" for both the March and April 2026
announcement pages, which looks like a labeling error on their end rather
than an actual duplicate issue number; the exact issue number for the
April articles should be confirmed against the printed cover if it is
ever needed for a formal citation.

## Contamination-risk flag — 3 of 20 predate 2026

Three articles in the set are **not** from 2026 issues, contradicting the
contamination-free assumption above. TDK's PDF archive dates them well
before a typical pretraining cutoff:

| # | source file | Title | Author | Actual publication | Evidence |
|---|---|---|---|---|---|
| 13 | `999.txt` | Saniye Teyzenin Kedileri | Ahmet Yılmaz | **April 2024** | [PDF upload path `2024/04`](https://tdk.gov.tr/wp-content/uploads/2024/04/Ahmet-Yilmaz-_o_-SANIYE-TEYZENIN-KEDILERI-_-4.pdf) |
| 14 | `155.txt` | Yitirdiklerimiz — Prof. Dr. Zeynep Korkmaz | Şener Mete | **March 2025** | [PDF upload path `2025/03`](https://tdk.gov.tr/wp-content/uploads/2025/03/YITIRDIKLERIMIZ.pdf) |
| 15 | `123.txt` | İlk Tanışma/Karşılaşma, Diriliş Gazetesi, Okul Yılları 1983-1990 (Part I) | Mustafa Kirenci | **August 2025** | [PDF upload path `2025/08`](https://tdk.gov.tr/wp-content/uploads/2025/08/Mustafa-Kirenci-_-E-_-Ilk-karsilasma-dirilis-gazetesi.-_10.pdf); its sequel "Diriliş Yılları" (`222.txt`, above) ran in the confirmed February 2026 issue. |

`999.txt` in particular (April 2024) may predate the pretraining cutoff of
some models by only a few months, so it should not be assumed
contamination-free without further checking. Any paper text or README
claiming "all 2026, hence contamination-free" should be corrected — either
by excluding these three texts from the held-out set, or by qualifying the
claim (e.g. "predominantly 2026, with three texts from 2024–2025").

## Unresolved — issue not confirmed (5 of 20)

The following 5 articles could not be matched to a specific 2026 issue
(checked against the full tables of contents for January–July 2026) or
located in TDK's PDF archive by title search. They may belong to an
issue published after July 2026 (TDK's online back-issue archive only
listed through July at the time of this check) or to an older issue not
indexed by title search:

| # | source file | Title | Author |
|---|---|---|---|
| 16 | `12.txt` | Dr. Murat Gök Anısına | Erkan Akkuş |
| 17 | `14.txt` | Kuşlar ve Geçmeyen Şeyler Üzerine | Seda Altundal |
| 18 | `15.txt` | Geçmişe Ait Notlar (Part II) | Âlim Kahraman |
| 19 | `444.txt` | Ah İstanbul! | Ayşe Yazıcı Yavuz |
| 20 | `666.txt` | Yine Geç Kaldım Anne | Mustafa Çiftci |

All 20 entries in `tdk_2026.jsonl` are accounted for across the three
tables above (12 confirmed + 3 contamination-risk + 5 unresolved = 20).

## License / copyright

*Türk Dili* content is copyrighted by TDK. This evaluation set is shared
privately, for academic research/evaluation purposes only, and should not
be redistributed.
