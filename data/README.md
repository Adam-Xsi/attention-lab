# Data

Five Sherlock Holmes books by Arthur Conan Doyle (1859-1930), published 1892-1917.

| Split | Book | First published | Source |
| --- | --- | --- | --- |
| train | The Adventures of Sherlock Holmes | 1892 | [eBook 1661](https://www.gutenberg.org/ebooks/1661) |
| train | The Memoirs of Sherlock Holmes | 1894 | [eBook 834](https://www.gutenberg.org/ebooks/834) |
| train | The Return of Sherlock Holmes | 1905 | [eBook 108](https://www.gutenberg.org/ebooks/108) |
| train | His Last Bow | 1917 | [eBook 2350](https://www.gutenberg.org/ebooks/2350) |
| validation | The Hound of the Baskervilles | 1902 | [eBook 2852](https://www.gutenberg.org/ebooks/2852) |

Validation uses a separate novel, so no passage appears in both splits.

## Rights

These works are in the public domain in the United States and in countries where copyright lasts for the author's life plus 70 years. The texts come from [Project Gutenberg](https://www.gutenberg.org). Following section 1.C of the [Project Gutenberg license](https://www.gutenberg.org/policy/license.html), the header, footer and all references to Project Gutenberg were removed. The texts are not covered by this repository's MIT license. Check the rules in your own country before redistributing them.

## Preparation

`python -m attention_lab.prepare_data` rebuilds both files:

- drops front matter, tables of contents and "THE END";
- joins each paragraph into one line;
- replaces typographic quotes and dashes with ASCII, strips accents and italic markers, and drops a few rare symbols.

Tiny Shakespeare was considered and not used, because its source edition and license are not documented.
