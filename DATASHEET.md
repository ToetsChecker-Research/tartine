# Datasheet: Boterham corpus

This is an English rendering of the datasheet that `scripts/schrijf_datasheet.py` generates in Dutch. The numbers are identical.

This file is the evidence behind the claim that Boterham was trained
exclusively on lawfully obtained, privacy-free data.

- documents: **4,226,656**
- characters: **35,646,621,375**
- estimated tokens: **~9,901,839,270**
- shards: **85** in `data/schoon`

The corpus was built in more than one round: a full build, followed by
additions that leave the existing shards in place and append new ones after
them. The tables below are the rounds added together.

| round | documents | characters |
|---|---:|---:|
| 15-09-2026 15:03 (`corpus_rapport.json`) | 1,281,892 | 20,560,442,122 |
| 15-09-2026 22:09 (`corpus_rapport_aanvulling.json`) | 2,944,764 | 15,086,179,253 |

An addition build reads its sources again and, in doing so, also assesses
the documents that an earlier round had already rejected. The `ingelezen`
(read) column in the quality overview therefore counts those twice. The
document and character counts below refer to what is in the shards, and
those are exact.

## Sources and licenses

| source | collection | license | documents | tokens (estimate) |
|---|---|---|---:|---:|
| wikipedia_en | `engels` | Creative Commons BY-SA 4.0 | 1,849,467 | 2,711,121,177 |
| wikipedia | `nederlands` | Creative Commons BY-SA 4.0 | 822,652 | 584,844,608 |
| rechtspraak | `nederlands` | Public domain (Dutch Copyright Act, Art. 11) | 669,724 | 2,862,734,995 |
| doab_en | `engels` | Creative Commons BY 4.0 | 122,677 | 825,403,769 |
| eurlex_en | `engels` | EU reuse decision 2011/833/EU | 103,382 | 642,802,400 |
| eurlex | `nederlands` | EU reuse decision 2011/833/EU | 101,102 | 564,320,003 |
| europarl | `nederlands` | EU reuse decision 2011/833/EU | 78,921 | 90,881,261 |
| kamervragen | `nederlands` | Freely reusable (Dutch Copyright Act, Art. 15b) | 73,963 | 126,333,447 |
| europarl_en | `engels` | EU reuse decision 2011/833/EU | 71,924 | 83,111,980 |
| news_en | `engels` | Creative Commons BY 4.0 | 55,581 | 54,312,883 |
| wikibooks_en | `engels` | Creative Commons BY-SA 4.0 | 53,901 | 94,467,731 |
| pressbooks_en | `engels` | Creative Commons BY 4.0 | 42,436 | 120,541,976 |
| libretexts_en | `engels` | Creative Commons BY 4.0 | 28,116 | 65,144,957 |
| handelingen | `nederlands` | Freely reusable (Dutch Copyright Act, Art. 15b) | 24,978 | 360,945,616 |
| kamerstukken | `nederlands` | Freely reusable (Dutch Copyright Act, Art. 15b) | 23,625 | 87,781,868 |
| wikinews_en | `engels` | Creative Commons BY 2.5 | 21,270 | 12,687,451 |
| pubmed_en | `engels` | Creative Commons BY 4.0 | 16,456 | 122,122,180 |
| wetten | `nederlands` | Public domain (Dutch Copyright Act, Art. 11) | 16,260 | 66,734,285 |
| wikiwijs | `nederlands` | Creative Commons BY-SA 4.0 | 8,933 | 24,953,466 |
| wikibooks | `nederlands` | Creative Commons BY-SA 4.0 | 5,810 | 7,032,753 |
| belgischstaatsblad | `nederlands` | Public domain (Belgian Code of Economic Law, WER Art. XI.172 §2) | 5,496 | 14,396,357 |
| kamerdebatten | `nederlands` | Freely reusable (Dutch Copyright Act, Art. 15b) | 5,333 | 80,860,728 |
| examens | `nederlands` | `cvte-bronvermelding-ongewijzigd` (CvTE terms: attribution, unmodified) | 4,893 | 1,254,396 |
| wikinews | `nederlands` | Creative Commons BY 2.5 | 4,255 | 1,785,121 |
| rijksoverheid | `nederlands` | `cc0-1.0` | 3,215 | 2,298,109 |
| oercommons_en | `engels` | Public domain (copyright expired) | 3,209 | 9,208,134 |
| wikisource | `nederlands` | Creative Commons BY-SA 4.0 | 2,984 | 5,738,410 |
| gutenberg_en | `engels` | Public domain (copyright expired) | 2,726 | 263,167,256 |
| staatsblad | `nederlands` | Public domain (Dutch Copyright Act, Art. 11) | 2,109 | 12,951,478 |
| pdreview_en | `engels` | Creative Commons BY-SA 4.0 | 1,258 | 1,900,461 |

## Collections

Every document carries a `collection` field. It makes it possible to split
the dataset without having to know the source names:

| collection | contents |
|---|---|
| `nederlands` | Dutch-language source material |
| `engels` | English-language source material |
| `bench` | Train split of an existing benchmark |

**Note: for the sources below, the `collection` field in the shards is
wrong.** They were not in the source table at build time, and in that case
the build falls back to `nederlands`. The table above gives the collection
they belong to; anyone who filters on the field will get them wrong. This
will be corrected once the shards are rewritten.

| source | belongs in | appears in the shards as |
|---|---|---|
| doab_en | `engels` | `nederlands` |
| libretexts_en | `engels` | `nederlands` |
| news_en | `engels` | `nederlands` |
| pressbooks_en | `engels` | `nederlands` |

`bench` is kept separate because that data has one property the rest does
not have: it comes with a test set that is also measured. Of SQuAD-nl, only
the train split is included, and the ids that EuroEval uses as test,
validation or few-shot examples were removed beforehand. Anyone who wants to
verify a score without that data can filter the collection out.

Two legal bases, not one. **Article 11** of the Dutch Copyright Act
(Auteurswet) states that no copyright subsists in laws, decrees, regulations
and judicial decisions issued by the public authorities. That covers case
law (rechtspraak), the Staatsblad (Bulletin of Acts and Decrees) and the
Basiswettenbestand (the government database of consolidated legislation).

A debate transcript or an explanatory memorandum (memorie van toelichting)
is none of those four and falls under **Article 15b**: a work that has been
made public by or on behalf of the public authorities may be further
reproduced, unless the copyright has been expressly reserved.

A point of attention for Kamerstukken (parliamentary papers): annexes do not
always come from the government. External research reports and submitted
documents may carry third-party copyright, and Article 15b applies only where
the public authority itself is the author or the successor in title.

## Benchmark decontamination

Every document was compared against an index of **17,261,812 unique 13-grams** from the test sets of: arc-nl, belebele-nl, conll-nl, copa-nl, dbrd, duidelijke-taal, dutch-cola, dutch-cola-full, dutch-proverbs, gerlangmod-nl, goldenswag-nl, hellaswag-nl, include-nl, mbbq-nl, mmlu-nl, multi-ifeval-nl, multi-wiki-qa-nl, multiloko-nl, ragtruth-nl, scala-nl, sick-nl, squad-nl, valeu-nl, wiki-lingua-nl, winogrande-nl, zebra-puzzles-easy-nl, zebra-puzzles-hard-nl, squad-nl-upstream, squad-nl-nfi, wikilingua-upstream, mmlu-upstream, scala-nl-upstream.

Documents that shared even a single 13-gram with a benchmark were removed
entirely: **61,569 of 4,479,076** (1.375%) during the build, using the index
as it stood at the time (17,261,812 13-grams from 32 source sets).

This is necessary because SQuAD-nl is built on Dutch Wikipedia paragraphs
and ScaLA-nl on the UD treebanks Alpino and LassySmall. Without this step,
part of the test questions would appear verbatim in the training data and a
high score would mean nothing.

## Personal data

Each source has its own policy; see `src/data/pii.py`. Rechtspraak.nl (the
publication portal of the Dutch judiciary) pseudonymises only the parties to
the proceedings; lawyers, judges and court clerks appear in full and are
replaced by us all the same. In Handelingen (the verbatim record of
parliamentary proceedings), the names of members of parliament are kept:
they are office holders in a record that is published precisely so that it
can be checked, and erasing them destroys the speaker structure.

The type codes in the table are the identifiers used in `src/data/pii.py`:

| type | meaning |
|---|---|
| `naam_met_titel` | name preceded by a title |
| `naam_na_functie` | name following a function or job title |
| `initialen_naam` | name with initials |
| `adres` | street address |
| `postcode` | postal code |
| `email` | email address |
| `telefoon` | phone number |
| `bsn` | citizen service number (BSN) |
| `iban` | IBAN |
| `betaalkaart` | payment card number |
| `kenteken` | vehicle registration number |
| `geboortedatum` | date of birth |

| source | type | count |
|---|---|---:|
| belgischstaatsblad | naam_met_titel | 971 |
| belgischstaatsblad | adres | 789 |
| belgischstaatsblad | initialen_naam | 356 |
| belgischstaatsblad | email | 106 |
| belgischstaatsblad | betaalkaart | 104 |
| belgischstaatsblad | iban | 86 |
| belgischstaatsblad | telefoon | 63 |
| belgischstaatsblad | naam_na_functie | 23 |
| belgischstaatsblad | bsn | 8 |
| belgischstaatsblad | geboortedatum | 7 |
| belgischstaatsblad | postcode | 1 |
| doab_en | betaalkaart | 5,090 |
| doab_en | email | 2,846 |
| doab_en | telefoon | 1,914 |
| doab_en | bsn | 783 |
| doab_en | kenteken | 544 |
| doab_en | postcode | 106 |
| doab_en | iban | 2 |
| eurlex | email | 9,931 |
| eurlex | bsn | 3,074 |
| eurlex | telefoon | 1,402 |
| eurlex | betaalkaart | 657 |
| eurlex | postcode | 626 |
| eurlex | geboortedatum | 619 |
| eurlex | kenteken | 360 |
| eurlex | iban | 20 |
| eurlex_en | naam_met_titel | 48,888 |
| eurlex_en | initialen_naam | 22,338 |
| eurlex_en | email | 10,155 |
| eurlex_en | adres | 3,146 |
| eurlex_en | bsn | 2,991 |
| eurlex_en | telefoon | 1,301 |
| eurlex_en | betaalkaart | 796 |
| eurlex_en | kenteken | 732 |
| eurlex_en | postcode | 610 |
| eurlex_en | iban | 20 |
| europarl_en | telefoon | 5 |
| europarl_en | email | 2 |
| examens | naam_met_titel | 47 |
| examens | betaalkaart | 5 |
| examens | telefoon | 3 |
| examens | adres | 1 |
| gutenberg_en | betaalkaart | 47 |
| gutenberg_en | email | 44 |
| handelingen | adres | 121 |
| handelingen | betaalkaart | 26 |
| handelingen | geboortedatum | 26 |
| handelingen | email | 13 |
| handelingen | postcode | 10 |
| handelingen | telefoon | 4 |
| handelingen | kenteken | 1 |
| kamerdebatten | naam_met_titel | 117,915 |
| kamerdebatten | initialen_naam | 664 |
| kamerdebatten | adres | 40 |
| kamerdebatten | email | 7 |
| kamerdebatten | geboortedatum | 7 |
| kamerdebatten | naam_na_functie | 3 |
| kamerdebatten | telefoon | 1 |
| kamerstukken | betaalkaart | 1,861 |
| kamerstukken | adres | 194 |
| kamerstukken | telefoon | 32 |
| kamerstukken | kenteken | 23 |
| kamerstukken | postcode | 20 |
| kamerstukken | email | 11 |
| kamerstukken | bsn | 10 |
| kamerstukken | geboortedatum | 2 |
| kamervragen | naam_met_titel | 22,848 |
| kamervragen | initialen_naam | 1,755 |
| kamervragen | betaalkaart | 876 |
| kamervragen | adres | 488 |
| kamervragen | bsn | 157 |
| kamervragen | telefoon | 130 |
| kamervragen | naam_na_functie | 73 |
| kamervragen | email | 45 |
| kamervragen | kenteken | 25 |
| kamervragen | postcode | 7 |
| kamervragen | geboortedatum | 4 |
| libretexts_en | betaalkaart | 284 |
| libretexts_en | telefoon | 165 |
| libretexts_en | bsn | 39 |
| libretexts_en | kenteken | 10 |
| libretexts_en | email | 6 |
| news_en | email | 281 |
| news_en | betaalkaart | 40 |
| news_en | telefoon | 32 |
| news_en | bsn | 9 |
| news_en | kenteken | 5 |
| news_en | iban | 4 |
| oercommons_en | initialen_naam | 1,504 |
| oercommons_en | naam_met_titel | 624 |
| oercommons_en | email | 18 |
| oercommons_en | betaalkaart | 18 |
| oercommons_en | telefoon | 13 |
| oercommons_en | bsn | 10 |
| pdreview_en | naam_met_titel | 375 |
| pdreview_en | initialen_naam | 90 |
| pressbooks_en | betaalkaart | 848 |
| pressbooks_en | telefoon | 451 |
| pressbooks_en | email | 226 |
| pressbooks_en | bsn | 127 |
| pressbooks_en | kenteken | 15 |
| pressbooks_en | iban | 1 |
| pubmed_en | betaalkaart | 865 |
| pubmed_en | kenteken | 131 |
| pubmed_en | bsn | 76 |
| pubmed_en | telefoon | 45 |
| pubmed_en | email | 8 |
| pubmed_en | iban | 1 |
| pubmed_en | postcode | 1 |
| rechtspraak | naam_met_titel | 2,291,871 |
| rechtspraak | initialen_naam | 993,765 |
| rechtspraak | naam_na_functie | 226,043 |
| rechtspraak | postcode | 80,097 |
| rechtspraak | adres | 65,010 |
| rechtspraak | telefoon | 30,470 |
| rechtspraak | bsn | 11,941 |
| rechtspraak | geboortedatum | 9,339 |
| rechtspraak | kenteken | 9,096 |
| rechtspraak | email | 4,275 |
| rechtspraak | betaalkaart | 3,962 |
| rechtspraak | iban | 369 |
| europarl | telefoon | 4 |
| europarl | email | 2 |
| europarl | geboortedatum | 1 |
| europarl | bsn | 1 |
| rijksoverheid | email | 140 |
| rijksoverheid | telefoon | 21 |
| rijksoverheid | postcode | 15 |
| rijksoverheid | initialen_naam | 8 |
| rijksoverheid | naam_met_titel | 6 |
| rijksoverheid | adres | 2 |
| staatsblad | betaalkaart | 53 |
| staatsblad | telefoon | 15 |
| staatsblad | postcode | 13 |
| staatsblad | adres | 6 |
| staatsblad | bsn | 5 |
| staatsblad | kenteken | 1 |
| staatsblad | email | 1 |
| wetten | postcode | 1,244 |
| wetten | email | 923 |
| wetten | telefoon | 402 |
| wetten | betaalkaart | 225 |
| wetten | kenteken | 183 |
| wetten | bsn | 60 |
| wetten | iban | 18 |
| wetten | geboortedatum | 3 |
| wikibooks | geboortedatum | 29 |
| wikibooks | telefoon | 22 |
| wikibooks | email | 21 |
| wikibooks | betaalkaart | 14 |
| wikibooks | postcode | 8 |
| wikibooks | bsn | 1 |
| wikibooks_en | email | 1,018 |
| wikibooks_en | betaalkaart | 579 |
| wikibooks_en | telefoon | 519 |
| wikibooks_en | bsn | 135 |
| wikibooks_en | kenteken | 25 |
| wikibooks_en | postcode | 1 |
| wikinews | email | 314 |
| wikinews | naam_met_titel | 61 |
| wikinews | adres | 42 |
| wikinews | initialen_naam | 31 |
| wikinews | betaalkaart | 4 |
| wikinews | telefoon | 2 |
| wikinews | iban | 1 |
| wikinews | postcode | 1 |
| wikinews | geboortedatum | 1 |
| wikinews_en | email | 163 |
| wikinews_en | telefoon | 10 |
| wikinews_en | kenteken | 4 |
| wikinews_en | adres | 1 |
| wikipedia | geboortedatum | 5,160 |
| wikipedia | telefoon | 3,546 |
| wikipedia | betaalkaart | 1,485 |
| wikipedia | bsn | 694 |
| wikipedia | kenteken | 505 |
| wikipedia | postcode | 195 |
| wikipedia | email | 74 |
| wikipedia | iban | 5 |
| wikipedia_en | betaalkaart | 3,653 |
| wikipedia_en | telefoon | 3,240 |
| wikipedia_en | kenteken | 2,133 |
| wikipedia_en | bsn | 681 |
| wikipedia_en | email | 498 |
| wikipedia_en | postcode | 39 |
| wikipedia_en | iban | 3 |
| wikipedia_en | geboortedatum | 1 |
| wikiwijs | naam_met_titel | 2,328 |
| wikiwijs | email | 788 |
| wikiwijs | initialen_naam | 759 |
| wikiwijs | telefoon | 597 |
| wikiwijs | adres | 344 |
| wikiwijs | postcode | 236 |
| wikiwijs | geboortedatum | 181 |
| wikiwijs | betaalkaart | 76 |
| wikiwijs | bsn | 11 |
| wikiwijs | naam_na_functie | 5 |
| wikiwijs | kenteken | 2 |
| wikisource | geboortedatum | 4 |
| wikisource | betaalkaart | 1 |

## Quality filter

Thresholds differ per source: legislation is by definition an enumeration,
and debate transcripts repeat speaker labels. See `PROFIELEN` in
`src/data/clean.py`.

The rejection reasons in the table are the identifiers used in
`src/data/clean.py`:

| reason | meaning |
|---|---|
| `te_kort` | too short |
| `te_lang` | too long |
| `te_weinig_woorden` | too few words |
| `woordlengte` | mean word length outside the allowed range |
| `weinig_letterwoorden` | too few words that contain letters |
| `weinig_lettertekens` | too few alphabetic characters |
| `schreeuwt` | too many capital letters ("shouting") |
| `ander_schrift` | too much non-Latin script |
| `te_veel_symbolen` | too many symbols per word |
| `opsomming` | too many bullet lines |
| `afgekapte_regels` | too many lines ending in an ellipsis |
| `dubbele_regels` | too many duplicate lines |
| `dubbele_regels_tekens` | too many characters in duplicate lines |
| `herhaald_2gram`, `herhaald_3gram` | the most frequent 2-gram or 3-gram covers too much of the text |
| `herhaald_5gram_tekens` to `herhaald_10gram_tekens` | too many characters in repeated n-grams of that length |
| `geen_stopwoorden` | too few distinct stopwords |
| `niet_nederlands`, `niet_engels` | not recognised as Dutch or English |
| `titel_zonder_inhoud` | a title without content (such as a list of incoming documents) |
| `sjabloongaten` | too many unfilled template gaps in the raw wiki text |
| `doorverwijspagina` | disambiguation page |

| source | rejection reason | documents |
|---|---|---:|
| belgischstaatsblad | herhaald_5gram_tekens | 1,158 |
| belgischstaatsblad | weinig_letterwoorden | 270 |
| belgischstaatsblad | te_weinig_woorden | 134 |
| belgischstaatsblad | herhaald_6gram_tekens | 99 |
| belgischstaatsblad | herhaald_7gram_tekens | 66 |
| belgischstaatsblad | herhaald_8gram_tekens | 43 |
| belgischstaatsblad | herhaald_9gram_tekens | 34 |
| belgischstaatsblad | te_kort | 30 |
| belgischstaatsblad | herhaald_10gram_tekens | 17 |
| belgischstaatsblad | weinig_lettertekens | 16 |
| belgischstaatsblad | herhaald_3gram | 12 |
| belgischstaatsblad | niet_nederlands | 8 |
| belgischstaatsblad | schreeuwt | 8 |
| belgischstaatsblad | te_lang | 7 |
| belgischstaatsblad | te_veel_symbolen | 6 |
| belgischstaatsblad | geen_stopwoorden | 1 |
| belgischstaatsblad | herhaald_2gram | 1 |
| belgischstaatsblad | dubbele_regels | 1 |
| doab_en | herhaald_5gram_tekens | 29,913 |
| doab_en | te_weinig_woorden | 1,233 |
| doab_en | niet_engels | 877 |
| doab_en | herhaald_6gram_tekens | 754 |
| doab_en | weinig_lettertekens | 701 |
| doab_en | herhaald_7gram_tekens | 629 |
| doab_en | herhaald_8gram_tekens | 476 |
| doab_en | herhaald_9gram_tekens | 415 |
| doab_en | herhaald_10gram_tekens | 359 |
| doab_en | weinig_letterwoorden | 232 |
| doab_en | te_kort | 186 |
| doab_en | opsomming | 118 |
| doab_en | te_lang | 92 |
| doab_en | te_veel_symbolen | 88 |
| doab_en | herhaald_3gram | 75 |
| doab_en | dubbele_regels | 67 |
| doab_en | dubbele_regels_tekens | 22 |
| doab_en | geen_stopwoorden | 16 |
| doab_en | herhaald_2gram | 15 |
| doab_en | woordlengte | 6 |
| doab_en | schreeuwt | 6 |
| doab_en | ander_schrift | 3 |
| doab_en | afgekapte_regels | 2 |
| eurlex | herhaald_5gram_tekens | 5,654 |
| eurlex | weinig_letterwoorden | 1,291 |
| eurlex | dubbele_regels | 1,043 |
| eurlex | herhaald_6gram_tekens | 550 |
| eurlex | herhaald_7gram_tekens | 343 |
| eurlex | te_lang | 319 |
| eurlex | herhaald_8gram_tekens | 274 |
| eurlex | weinig_lettertekens | 227 |
| eurlex | herhaald_9gram_tekens | 174 |
| eurlex | herhaald_10gram_tekens | 138 |
| eurlex | niet_nederlands | 118 |
| eurlex | schreeuwt | 90 |
| eurlex | ander_schrift | 48 |
| eurlex | dubbele_regels_tekens | 21 |
| eurlex | herhaald_2gram | 18 |
| eurlex | herhaald_3gram | 17 |
| eurlex | woordlengte | 16 |
| eurlex | afgekapte_regels | 10 |
| eurlex | te_veel_symbolen | 7 |
| eurlex | opsomming | 3 |
| eurlex | geen_stopwoorden | 3 |
| eurlex_en | herhaald_5gram_tekens | 5,876 |
| eurlex_en | weinig_letterwoorden | 1,306 |
| eurlex_en | dubbele_regels | 981 |
| eurlex_en | herhaald_6gram_tekens | 503 |
| eurlex_en | weinig_lettertekens | 440 |
| eurlex_en | te_lang | 409 |
| eurlex_en | herhaald_7gram_tekens | 333 |
| eurlex_en | herhaald_8gram_tekens | 251 |
| eurlex_en | herhaald_9gram_tekens | 192 |
| eurlex_en | niet_engels | 189 |
| eurlex_en | herhaald_10gram_tekens | 131 |
| eurlex_en | schreeuwt | 113 |
| eurlex_en | ander_schrift | 47 |
| eurlex_en | woordlengte | 21 |
| eurlex_en | dubbele_regels_tekens | 15 |
| eurlex_en | herhaald_3gram | 11 |
| eurlex_en | afgekapte_regels | 10 |
| eurlex_en | te_veel_symbolen | 7 |
| eurlex_en | herhaald_2gram | 6 |
| eurlex_en | opsomming | 5 |
| europarl | herhaald_5gram_tekens | 235 |
| europarl | herhaald_8gram_tekens | 50 |
| europarl | herhaald_6gram_tekens | 48 |
| europarl | herhaald_7gram_tekens | 36 |
| europarl | herhaald_10gram_tekens | 27 |
| europarl | herhaald_9gram_tekens | 25 |
| europarl | weinig_letterwoorden | 3 |
| europarl | opsomming | 1 |
| europarl | dubbele_regels | 1 |
| europarl_en | herhaald_5gram_tekens | 247 |
| europarl_en | herhaald_6gram_tekens | 45 |
| europarl_en | herhaald_9gram_tekens | 36 |
| europarl_en | herhaald_7gram_tekens | 32 |
| europarl_en | herhaald_8gram_tekens | 28 |
| europarl_en | herhaald_10gram_tekens | 20 |
| europarl_en | weinig_letterwoorden | 4 |
| europarl_en | opsomming | 1 |
| examens | weinig_letterwoorden | 572 |
| examens | herhaald_5gram_tekens | 166 |
| examens | te_veel_symbolen | 68 |
| examens | weinig_lettertekens | 23 |
| examens | herhaald_6gram_tekens | 11 |
| examens | herhaald_7gram_tekens | 9 |
| examens | woordlengte | 8 |
| examens | herhaald_3gram | 7 |
| examens | herhaald_2gram | 7 |
| examens | herhaald_8gram_tekens | 5 |
| examens | niet_nederlands | 4 |
| examens | herhaald_9gram_tekens | 3 |
| examens | dubbele_regels | 2 |
| examens | herhaald_10gram_tekens | 1 |
| examens | te_weinig_woorden | 1 |
| gutenberg_en | herhaald_5gram_tekens | 16 |
| gutenberg_en | niet_engels | 8 |
| gutenberg_en | herhaald_10gram_tekens | 5 |
| gutenberg_en | herhaald_8gram_tekens | 4 |
| gutenberg_en | te_lang | 3 |
| gutenberg_en | herhaald_9gram_tekens | 3 |
| gutenberg_en | herhaald_7gram_tekens | 2 |
| gutenberg_en | herhaald_6gram_tekens | 2 |
| gutenberg_en | dubbele_regels | 1 |
| gutenberg_en | opsomming | 1 |
| handelingen | herhaald_5gram_tekens | 3,522 |
| handelingen | titel_zonder_inhoud | 2,040 |
| handelingen | herhaald_6gram_tekens | 205 |
| handelingen | herhaald_7gram_tekens | 149 |
| handelingen | herhaald_9gram_tekens | 116 |
| handelingen | herhaald_8gram_tekens | 108 |
| handelingen | herhaald_10gram_tekens | 90 |
| handelingen | opsomming | 69 |
| handelingen | te_lang | 39 |
| handelingen | dubbele_regels | 26 |
| handelingen | herhaald_3gram | 26 |
| handelingen | weinig_lettertekens | 19 |
| handelingen | weinig_letterwoorden | 13 |
| handelingen | niet_nederlands | 7 |
| handelingen | herhaald_2gram | 4 |
| handelingen | woordlengte | 2 |
| handelingen | geen_stopwoorden | 1 |
| handelingen | schreeuwt | 1 |
| kamerdebatten | te_kort | 1,437 |
| kamerdebatten | herhaald_5gram_tekens | 1,093 |
| kamerdebatten | weinig_lettertekens | 122 |
| kamerdebatten | weinig_letterwoorden | 82 |
| kamerdebatten | herhaald_9gram_tekens | 70 |
| kamerdebatten | herhaald_10gram_tekens | 58 |
| kamerdebatten | herhaald_8gram_tekens | 41 |
| kamerdebatten | herhaald_6gram_tekens | 38 |
| kamerdebatten | herhaald_7gram_tekens | 38 |
| kamerdebatten | te_lang | 23 |
| kamerdebatten | dubbele_regels | 6 |
| kamerdebatten | herhaald_3gram | 2 |
| kamerdebatten | dubbele_regels_tekens | 1 |
| kamerstukken | herhaald_5gram_tekens | 2,386 |
| kamerstukken | weinig_letterwoorden | 274 |
| kamerstukken | herhaald_6gram_tekens | 118 |
| kamerstukken | herhaald_7gram_tekens | 68 |
| kamerstukken | herhaald_8gram_tekens | 62 |
| kamerstukken | herhaald_10gram_tekens | 59 |
| kamerstukken | herhaald_9gram_tekens | 53 |
| kamerstukken | te_lang | 36 |
| kamerstukken | titel_zonder_inhoud | 23 |
| kamerstukken | dubbele_regels | 21 |
| kamerstukken | niet_nederlands | 9 |
| kamerstukken | herhaald_3gram | 8 |
| kamerstukken | herhaald_2gram | 3 |
| kamerstukken | dubbele_regels_tekens | 1 |
| kamerstukken | te_veel_symbolen | 1 |
| kamerstukken | schreeuwt | 1 |
| kamervragen | titel_zonder_inhoud | 13,990 |
| kamervragen | herhaald_5gram_tekens | 434 |
| kamervragen | herhaald_9gram_tekens | 218 |
| kamervragen | herhaald_8gram_tekens | 205 |
| kamervragen | herhaald_10gram_tekens | 204 |
| kamervragen | herhaald_7gram_tekens | 194 |
| kamervragen | herhaald_6gram_tekens | 171 |
| kamervragen | weinig_letterwoorden | 20 |
| kamervragen | dubbele_regels | 5 |
| kamervragen | opsomming | 2 |
| kamervragen | woordlengte | 1 |
| kamervragen | weinig_lettertekens | 1 |
| kamervragen | herhaald_3gram | 1 |
| libretexts_en | herhaald_5gram_tekens | 2,443 |
| libretexts_en | opsomming | 686 |
| libretexts_en | weinig_letterwoorden | 396 |
| libretexts_en | weinig_lettertekens | 192 |
| libretexts_en | herhaald_6gram_tekens | 180 |
| libretexts_en | herhaald_8gram_tekens | 160 |
| libretexts_en | niet_engels | 142 |
| libretexts_en | herhaald_7gram_tekens | 139 |
| libretexts_en | herhaald_9gram_tekens | 115 |
| libretexts_en | herhaald_10gram_tekens | 93 |
| libretexts_en | ander_schrift | 45 |
| libretexts_en | woordlengte | 39 |
| libretexts_en | dubbele_regels | 34 |
| libretexts_en | herhaald_3gram | 33 |
| libretexts_en | herhaald_2gram | 23 |
| libretexts_en | te_veel_symbolen | 22 |
| libretexts_en | dubbele_regels_tekens | 18 |
| libretexts_en | afgekapte_regels | 10 |
| libretexts_en | te_lang | 10 |
| libretexts_en | geen_stopwoorden | 10 |
| libretexts_en | schreeuwt | 4 |
| news_en | herhaald_5gram_tekens | 4,321 |
| news_en | ander_schrift | 1,786 |
| news_en | afgekapte_regels | 277 |
| news_en | herhaald_6gram_tekens | 266 |
| news_en | herhaald_7gram_tekens | 235 |
| news_en | herhaald_8gram_tekens | 182 |
| news_en | herhaald_9gram_tekens | 129 |
| news_en | herhaald_10gram_tekens | 89 |
| news_en | opsomming | 82 |
| news_en | dubbele_regels | 32 |
| news_en | niet_engels | 15 |
| news_en | te_veel_symbolen | 13 |
| news_en | herhaald_3gram | 6 |
| news_en | schreeuwt | 6 |
| news_en | herhaald_2gram | 3 |
| news_en | dubbele_regels_tekens | 3 |
| news_en | weinig_letterwoorden | 2 |
| news_en | weinig_lettertekens | 2 |
| news_en | te_weinig_woorden | 1 |
| oercommons_en | herhaald_5gram_tekens | 676 |
| oercommons_en | dubbele_regels | 229 |
| oercommons_en | dubbele_regels_tekens | 102 |
| oercommons_en | herhaald_6gram_tekens | 54 |
| oercommons_en | herhaald_7gram_tekens | 45 |
| oercommons_en | herhaald_9gram_tekens | 44 |
| oercommons_en | herhaald_10gram_tekens | 34 |
| oercommons_en | opsomming | 31 |
| oercommons_en | herhaald_8gram_tekens | 29 |
| oercommons_en | weinig_letterwoorden | 8 |
| oercommons_en | herhaald_2gram | 7 |
| oercommons_en | herhaald_3gram | 5 |
| oercommons_en | weinig_lettertekens | 5 |
| oercommons_en | niet_engels | 4 |
| oercommons_en | te_veel_symbolen | 4 |
| oercommons_en | te_lang | 3 |
| oercommons_en | ander_schrift | 2 |
| oercommons_en | woordlengte | 2 |
| oercommons_en | afgekapte_regels | 1 |
| oercommons_en | te_weinig_woorden | 1 |
| pdreview_en | herhaald_5gram_tekens | 2 |
| pdreview_en | dubbele_regels_tekens | 1 |
| pdreview_en | herhaald_7gram_tekens | 1 |
| pdreview_en | afgekapte_regels | 1 |
| pressbooks_en | herhaald_5gram_tekens | 2,701 |
| pressbooks_en | opsomming | 1,768 |
| pressbooks_en | weinig_letterwoorden | 419 |
| pressbooks_en | herhaald_6gram_tekens | 255 |
| pressbooks_en | herhaald_7gram_tekens | 233 |
| pressbooks_en | niet_engels | 230 |
| pressbooks_en | herhaald_8gram_tekens | 216 |
| pressbooks_en | herhaald_9gram_tekens | 175 |
| pressbooks_en | herhaald_10gram_tekens | 154 |
| pressbooks_en | weinig_lettertekens | 65 |
| pressbooks_en | afgekapte_regels | 63 |
| pressbooks_en | herhaald_3gram | 61 |
| pressbooks_en | ander_schrift | 58 |
| pressbooks_en | woordlengte | 47 |
| pressbooks_en | dubbele_regels | 45 |
| pressbooks_en | herhaald_2gram | 24 |
| pressbooks_en | dubbele_regels_tekens | 24 |
| pressbooks_en | te_veel_symbolen | 22 |
| pressbooks_en | schreeuwt | 16 |
| pressbooks_en | te_lang | 13 |
| pressbooks_en | geen_stopwoorden | 4 |
| pressbooks_en | te_weinig_woorden | 3 |
| pubmed_en | herhaald_5gram_tekens | 244 |
| pubmed_en | herhaald_8gram_tekens | 53 |
| pubmed_en | herhaald_10gram_tekens | 52 |
| pubmed_en | herhaald_9gram_tekens | 50 |
| pubmed_en | herhaald_7gram_tekens | 43 |
| pubmed_en | weinig_lettertekens | 30 |
| pubmed_en | weinig_letterwoorden | 25 |
| pubmed_en | herhaald_6gram_tekens | 24 |
| pubmed_en | opsomming | 11 |
| pubmed_en | dubbele_regels | 2 |
| pubmed_en | te_veel_symbolen | 2 |
| pubmed_en | niet_engels | 1 |
| rechtspraak | herhaald_5gram_tekens | 269,946 |
| rechtspraak | herhaald_6gram_tekens | 21,159 |
| rechtspraak | herhaald_7gram_tekens | 21,156 |
| rechtspraak | herhaald_8gram_tekens | 20,531 |
| rechtspraak | herhaald_9gram_tekens | 19,966 |
| rechtspraak | herhaald_10gram_tekens | 19,300 |
| rechtspraak | dubbele_regels | 1,571 |
| rechtspraak | opsomming | 1,127 |
| rechtspraak | niet_nederlands | 397 |
| rechtspraak | te_lang | 80 |
| rechtspraak | geen_stopwoorden | 55 |
| rechtspraak | te_veel_symbolen | 52 |
| rechtspraak | herhaald_3gram | 45 |
| rechtspraak | dubbele_regels_tekens | 25 |
| rechtspraak | weinig_letterwoorden | 24 |
| rechtspraak | weinig_lettertekens | 20 |
| rechtspraak | herhaald_2gram | 13 |
| rechtspraak | schreeuwt | 2 |
| rechtspraak | afgekapte_regels | 2 |
| rijksoverheid | herhaald_5gram_tekens | 258 |
| rijksoverheid | opsomming | 97 |
| rijksoverheid | weinig_letterwoorden | 21 |
| rijksoverheid | herhaald_6gram_tekens | 10 |
| rijksoverheid | herhaald_2gram | 9 |
| rijksoverheid | herhaald_3gram | 8 |
| rijksoverheid | herhaald_7gram_tekens | 5 |
| rijksoverheid | niet_nederlands | 5 |
| rijksoverheid | te_weinig_woorden | 4 |
| rijksoverheid | dubbele_regels | 3 |
| rijksoverheid | herhaald_9gram_tekens | 3 |
| rijksoverheid | herhaald_8gram_tekens | 2 |
| rijksoverheid | dubbele_regels_tekens | 1 |
| rijksoverheid | herhaald_10gram_tekens | 1 |
| rijksoverheid | weinig_lettertekens | 1 |
| staatsblad | herhaald_5gram_tekens | 416 |
| staatsblad | weinig_letterwoorden | 215 |
| staatsblad | herhaald_6gram_tekens | 35 |
| staatsblad | dubbele_regels | 17 |
| staatsblad | herhaald_7gram_tekens | 16 |
| staatsblad | herhaald_8gram_tekens | 10 |
| staatsblad | herhaald_9gram_tekens | 8 |
| staatsblad | herhaald_10gram_tekens | 5 |
| staatsblad | te_veel_symbolen | 3 |
| staatsblad | te_lang | 3 |
| staatsblad | weinig_lettertekens | 2 |
| staatsblad | woordlengte | 1 |
| wetten | niet_nederlands | 2,004 |
| wetten | herhaald_5gram_tekens | 1,103 |
| wetten | weinig_letterwoorden | 320 |
| wetten | herhaald_3gram | 91 |
| wetten | te_lang | 90 |
| wetten | herhaald_7gram_tekens | 77 |
| wetten | herhaald_6gram_tekens | 72 |
| wetten | dubbele_regels | 65 |
| wetten | geen_stopwoorden | 59 |
| wetten | te_veel_symbolen | 52 |
| wetten | weinig_lettertekens | 29 |
| wetten | herhaald_8gram_tekens | 24 |
| wetten | herhaald_9gram_tekens | 21 |
| wetten | herhaald_10gram_tekens | 14 |
| wetten | schreeuwt | 12 |
| wetten | afgekapte_regels | 12 |
| wetten | dubbele_regels_tekens | 6 |
| wetten | herhaald_2gram | 6 |
| wetten | woordlengte | 2 |
| wetten | opsomming | 2 |
| wetten | ander_schrift | 1 |
| wikibooks | herhaald_5gram_tekens | 231 |
| wikibooks | sjabloongaten | 157 |
| wikibooks | niet_nederlands | 123 |
| wikibooks | ander_schrift | 93 |
| wikibooks | te_kort | 32 |
| wikibooks | weinig_letterwoorden | 29 |
| wikibooks | geen_stopwoorden | 16 |
| wikibooks | afgekapte_regels | 13 |
| wikibooks | weinig_lettertekens | 12 |
| wikibooks | herhaald_2gram | 11 |
| wikibooks | herhaald_3gram | 11 |
| wikibooks | te_veel_symbolen | 10 |
| wikibooks | te_weinig_woorden | 10 |
| wikibooks | herhaald_6gram_tekens | 9 |
| wikibooks | opsomming | 8 |
| wikibooks | herhaald_8gram_tekens | 6 |
| wikibooks | dubbele_regels | 5 |
| wikibooks | herhaald_10gram_tekens | 5 |
| wikibooks | herhaald_9gram_tekens | 5 |
| wikibooks | woordlengte | 4 |
| wikibooks | herhaald_7gram_tekens | 3 |
| wikibooks_en | herhaald_5gram_tekens | 4,752 |
| wikibooks_en | weinig_letterwoorden | 985 |
| wikibooks_en | sjabloongaten | 877 |
| wikibooks_en | te_kort | 867 |
| wikibooks_en | niet_engels | 783 |
| wikibooks_en | weinig_lettertekens | 719 |
| wikibooks_en | geen_stopwoorden | 670 |
| wikibooks_en | ander_schrift | 528 |
| wikibooks_en | te_veel_symbolen | 170 |
| wikibooks_en | te_weinig_woorden | 155 |
| wikibooks_en | herhaald_3gram | 145 |
| wikibooks_en | herhaald_6gram_tekens | 137 |
| wikibooks_en | herhaald_7gram_tekens | 127 |
| wikibooks_en | herhaald_2gram | 111 |
| wikibooks_en | opsomming | 109 |
| wikibooks_en | woordlengte | 109 |
| wikibooks_en | herhaald_8gram_tekens | 107 |
| wikibooks_en | schreeuwt | 100 |
| wikibooks_en | herhaald_9gram_tekens | 89 |
| wikibooks_en | herhaald_10gram_tekens | 84 |
| wikibooks_en | dubbele_regels | 51 |
| wikibooks_en | afgekapte_regels | 42 |
| wikibooks_en | dubbele_regels_tekens | 26 |
| wikibooks_en | te_lang | 14 |
| wikinews | herhaald_5gram_tekens | 153 |
| wikinews | dubbele_regels | 21 |
| wikinews | herhaald_6gram_tekens | 9 |
| wikinews | sjabloongaten | 6 |
| wikinews | herhaald_3gram | 5 |
| wikinews | niet_nederlands | 4 |
| wikinews | herhaald_2gram | 2 |
| wikinews | herhaald_7gram_tekens | 2 |
| wikinews | herhaald_8gram_tekens | 1 |
| wikinews | ander_schrift | 1 |
| wikinews | herhaald_9gram_tekens | 1 |
| wikinews | woordlengte | 1 |
| wikinews_en | herhaald_5gram_tekens | 80 |
| wikinews_en | weinig_letterwoorden | 37 |
| wikinews_en | ander_schrift | 20 |
| wikinews_en | weinig_lettertekens | 19 |
| wikinews_en | niet_engels | 18 |
| wikinews_en | opsomming | 12 |
| wikinews_en | sjabloongaten | 11 |
| wikinews_en | herhaald_8gram_tekens | 8 |
| wikinews_en | herhaald_6gram_tekens | 7 |
| wikinews_en | herhaald_7gram_tekens | 7 |
| wikinews_en | herhaald_3gram | 5 |
| wikinews_en | herhaald_2gram | 2 |
| wikinews_en | herhaald_9gram_tekens | 2 |
| wikinews_en | schreeuwt | 2 |
| wikinews_en | woordlengte | 1 |
| wikinews_en | te_kort | 1 |
| wikipedia | herhaald_5gram_tekens | 14,743 |
| wikipedia | niet_nederlands | 9,927 |
| wikipedia | weinig_lettertekens | 5,793 |
| wikipedia | sjabloongaten | 4,453 |
| wikipedia | weinig_letterwoorden | 3,284 |
| wikipedia | herhaald_3gram | 1,743 |
| wikipedia | herhaald_2gram | 1,699 |
| wikipedia | doorverwijspagina | 978 |
| wikipedia | ander_schrift | 752 |
| wikipedia | te_weinig_woorden | 606 |
| wikipedia | opsomming | 591 |
| wikipedia | herhaald_6gram_tekens | 449 |
| wikipedia | dubbele_regels | 428 |
| wikipedia | geen_stopwoorden | 318 |
| wikipedia | herhaald_7gram_tekens | 314 |
| wikipedia | herhaald_8gram_tekens | 263 |
| wikipedia | te_kort | 236 |
| wikipedia | herhaald_9gram_tekens | 201 |
| wikipedia | afgekapte_regels | 182 |
| wikipedia | herhaald_10gram_tekens | 150 |
| wikipedia | woordlengte | 72 |
| wikipedia | schreeuwt | 12 |
| wikipedia | te_veel_symbolen | 11 |
| wikipedia_en | herhaald_5gram_tekens | 64,018 |
| wikipedia_en | niet_engels | 24,236 |
| wikipedia_en | sjabloongaten | 17,739 |
| wikipedia_en | te_weinig_woorden | 13,644 |
| wikipedia_en | te_kort | 6,483 |
| wikipedia_en | herhaald_3gram | 6,099 |
| wikipedia_en | doorverwijspagina | 5,664 |
| wikipedia_en | herhaald_2gram | 5,149 |
| wikipedia_en | weinig_letterwoorden | 4,185 |
| wikipedia_en | ander_schrift | 2,936 |
| wikipedia_en | herhaald_6gram_tekens | 2,506 |
| wikipedia_en | herhaald_7gram_tekens | 2,157 |
| wikipedia_en | herhaald_8gram_tekens | 1,759 |
| wikipedia_en | herhaald_9gram_tekens | 1,598 |
| wikipedia_en | weinig_lettertekens | 1,595 |
| wikipedia_en | herhaald_10gram_tekens | 1,228 |
| wikipedia_en | opsomming | 1,106 |
| wikipedia_en | geen_stopwoorden | 730 |
| wikipedia_en | dubbele_regels | 723 |
| wikipedia_en | schreeuwt | 114 |
| wikipedia_en | woordlengte | 97 |
| wikipedia_en | te_veel_symbolen | 86 |
| wikipedia_en | afgekapte_regels | 85 |
| wikipedia_en | dubbele_regels_tekens | 3 |
| wikisource | herhaald_5gram_tekens | 217 |
| wikisource | niet_nederlands | 132 |
| wikisource | opsomming | 77 |
| wikisource | dubbele_regels | 13 |
| wikisource | ander_schrift | 12 |
| wikisource | afgekapte_regels | 12 |
| wikisource | sjabloongaten | 11 |
| wikisource | herhaald_3gram | 9 |
| wikisource | weinig_letterwoorden | 8 |
| wikisource | herhaald_6gram_tekens | 6 |
| wikisource | herhaald_7gram_tekens | 5 |
| wikisource | weinig_lettertekens | 5 |
| wikisource | schreeuwt | 4 |
| wikisource | herhaald_8gram_tekens | 2 |
| wikisource | woordlengte | 2 |
| wikisource | te_veel_symbolen | 1 |
| wikisource | doorverwijspagina | 1 |
| wikisource | geen_stopwoorden | 1 |
| wikisource | te_kort | 1 |
| wikisource | herhaald_2gram | 1 |
| wikiwijs | herhaald_5gram_tekens | 1,430 |
| wikiwijs | niet_nederlands | 453 |
| wikiwijs | geen_stopwoorden | 258 |
| wikiwijs | herhaald_6gram_tekens | 131 |
| wikiwijs | herhaald_8gram_tekens | 105 |
| wikiwijs | herhaald_9gram_tekens | 101 |
| wikiwijs | dubbele_regels | 99 |
| wikiwijs | herhaald_7gram_tekens | 95 |
| wikiwijs | herhaald_10gram_tekens | 95 |
| wikiwijs | herhaald_3gram | 70 |
| wikiwijs | te_veel_symbolen | 41 |
| wikiwijs | herhaald_2gram | 38 |
| wikiwijs | weinig_letterwoorden | 25 |
| wikiwijs | dubbele_regels_tekens | 24 |
| wikiwijs | weinig_lettertekens | 10 |
| wikiwijs | schreeuwt | 4 |
| wikiwijs | opsomming | 3 |
| wikiwijs | woordlengte | 2 |
| wikiwijs | te_weinig_woorden | 2 |
| wikiwijs | te_lang | 1 |
| wikiwijs | afgekapte_regels | 1 |
