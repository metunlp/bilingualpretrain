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
contents published by TDK for each issue of *Türk Dili* (tdk.gov.tr), and
cross-checked against TDK's per-article PDF archive
(tdk.gov.tr/wp-content/uploads/...), whose PDF header prints the issue's
own volume/issue/month/year.

## Confirmed matches — 2026 issues (12 of 20)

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

Note: TDK's own site labels both the March and April 2026 announcement
pages "Sayı: 891" — likely a labeling error on their end; confirm the
exact April issue number against the printed cover if needed for a formal
citation.

## Contamination-risk flag — 7 of 20 predate 2026

Seven articles in the set are **not** from 2026 issues, contradicting the
contamination-free assumption above. Each is dated from its own PDF header
on tdk.gov.tr (volume/issue/month/year printed on the article itself):

| # | source file | Title | Author | Actual issue | Evidence |
|---|---|---|---|---|---|
| 13 | `999.txt` | Saniye Teyzenin Kedileri | Ahmet Yılmaz | **April 2024** | [PDF](https://tdk.gov.tr/wp-content/uploads/2024/04/Ahmet-Yilmaz-_o_-SANIYE-TEYZENIN-KEDILERI-_-4.pdf) |
| 14 | `155.txt` | Yitirdiklerimiz — Prof. Dr. Zeynep Korkmaz | Şener Mete | **No. 879, March 2025** | [PDF](https://tdk.gov.tr/wp-content/uploads/2025/03/YITIRDIKLERIMIZ.pdf); confirmed in No. 879's table of contents |
| 15 | `15.txt` | Geçmişe Ait Notlar (Part II) | Âlim Kahraman | **No. 879, March 2025** | Confirmed in No. 879's table of contents. This is a monthly diary series — Part III ran in No. 880/April 2025, Part IV in No. 881/May 2025 (headers verified), so Part II falls in No. 879/March 2025 |
| 16 | `12.txt` | Dr. Murat Gök Anısına | Erkan Akkuş | **No. 881, May 2025** | [PDF](https://tdk.gov.tr/wp-content/uploads/2025/05/Erkan-Akkus-_Anma_-Dr.-Murat-Gok-Anisina_-3.pdf) — header reads "ANMA MAYIS 2025 Yıl: 73 Sayı: 881"; also in No. 881's table of contents |
| 17 | `14.txt` | Kuşlar ve Geçmeyen Şeyler Üzerine | Seda Altundal | **No. 881, May 2025** | Kitaplık (book review) section of No. 881's table of contents |
| 18 | `123.txt` | İlk Tanışma, Diriliş Gazetesi, Okul Yılları 1983-1990 (Part I) | Mustafa Kirenci | **No. 881, May 2025** | Confirmed by exact title match in No. 881's table of contents. Note: a similarly-titled but distinct piece, "İlk Karşılaşma, Diriliş Gazetesi, Okul Yılları (1983-1990)", ran in No. 884/August 2025 — do not conflate the two when citing. |
| 19 | `666.txt` | Yine Geç Kaldım Anne | Mustafa Çiftci | **No. 884, August 2025** | [PDF](https://tdk.gov.tr/wp-content/uploads/2025/09/Mustafa-Ciftci-_-D-_-Yine-Gec-Kaldim-Anne-_2.pdf) — header reads "TÜRK DİLİ AĞUSTOS 2025 Yıl: 73 Sayı: 884"; confirmed in No. 884's table of contents |

`999.txt` (April 2024) is the most serious case — it may predate the
pretraining cutoff of some models by only a few months, so it should not
be assumed contamination-free without further checking. Any paper text or
README claiming "all 2026, hence contamination-free" needs correction —
either exclude these seven texts from the held-out set, or qualify the
claim (e.g. "predominantly 2026, with several texts from 2024–2025").

## Unresolved — issue not confirmed (1 of 20)

| # | source file | Title | Author |
|---|---|---|---|
| 20 | `444.txt` | Ah İstanbul! | Ayşe Yazıcı Yavuz |

Ayşe Yazıcı Yavuz is a long-time, recurring *Türk Dili* contributor (other
confirmed pieces by her: "Sandık Lekesi", No. 836/August 2021; "En Büyük
Suç", October 2021; "İsmiyle Müsemma", No. 856/April 2023), but "Ah
İstanbul!" specifically could not be matched to an issue — checked against
every 2026 issue January–August, and against her other known publications,
with no match found.

All 20 entries in `tdk_2026.jsonl` are accounted for: 12 confirmed 2026 +
7 confirmed pre-2026 (contamination risk) + 1 unresolved = 20.

## License / copyright

*Türk Dili* content is copyrighted by TDK. This evaluation set is shared
privately, for academic research/evaluation purposes only, and should not
be redistributed.
