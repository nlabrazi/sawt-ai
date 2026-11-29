<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Proprietary License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#description">Description</a></li>
        <li><a href="#architecture">Architecture &amp; Core Capabilities</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation &amp; Docker Compose</a></li>
        <li><a href="#web-usage">Web Usage &amp; Audio Policy</a></li>
        <li><a href="#android">Android App (Capacitor Beta)</a></li>
        <li><a href="#hadith-search">Hadith Search (Text &amp; Voice Beta)</a></li>
        <li><a href="#quran-content-tafsir">French Translation &amp; Tafsir Workflow</a></li>
        <li><a href="#public-pages-contact">Public Pages &amp; Contact Form</a></li>
        <li><a href="#environment-variables">Environment Variables</a></li>
      </ul>
    </li>
    <li><a href="#tests">Tests, Benchmarks &amp; CI/CD</a></li>
    <li>
      <a href="#contributing">Contributing</a>
      <ul>
        <li><a href="#license">License</a></li>
        <li><a href="#contact">Contact</a></li>
      </ul>
    </li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
<a id="about-the-project"></a>
# 🧠 About The Project — Sawt-AI

<p align="center">
  <a href="https://sawt-ai.nabster.dev">
    <img src="ui/public/assets/images/screenshot.png" alt="Sawt-AI Application Screenshot" width="100%" />
  </a>
</p>

<a id="description"></a>
### ℹ️ Description

**Sawt-AI** is an AI-powered web and Android application that identifies Quranic verses from live audio recitations or uploaded recordings, provides Tajwid and verified French translation/tafsir consultation, and offers French text and voice search across authentic HadeethEnc Hadith sources.

- 🎧 **Quran Recitation Recognition**: Transcribes Arabic recitations with **Faster-Whisper** (`ctranslate2`), ranks candidate passages with calibrated confidence thresholds, distinguishes confirmed verses from ambiguous proposals, and safely rejects non-Quranic speech, music, or silence.
- 🗣️ **Optional Imam Identification**: Integrates a **SpeechBrain** ECAPA speaker model mounted from `./training` when available.
- 📖 **Tajwid Reader & Verified French Tafsir**: Displays Arabic verse details with Tajwid rules, QuranEnc French translation, and human-verified French tafsir entries (Ibn Kathir / As-Sa‘di) backed by Supabase.
- 🔎 **Hadith Search (Beta)**: French typed and voice search (`POST /hadith/transcribe` + `POST /hadith/search`) combining strict keyword retrieval and multilingual E5-base semantic search over HadeethEnc — texts are never LLM-generated.
- 📱 **Web & Android (Capacitor 8)**: Nuxt 4 + Vue 3 frontend compiled both as an SSR web app and as an Android beta APK via Capacitor ([`ui/ANDROID.md`](ui/ANDROID.md)).
- 📊 **Analytics & Health Checks**: Extends **`@nlabrazi/nuxt-layer`** for self-hosted **Umami** analytics (`sawt-ai.nabster.dev`, excluding `/internal/**` and disabled in Android builds) and public `GET /api/health` on the UI alongside `GET /health` on FastAPI.

---

<a id="architecture"></a>
## ⚡ Architecture & Core Capabilities

The repository is split into two primary services orchestrated by [`docker-compose.yml`](docker-compose.yml):

| Service | Stack | Default Port | Responsibilities |
| :--- | :--- | :--- | :--- |
| **`ui`** | Nuxt 4, Vue 3, TypeScript, Motion-V, Capacitor 8, `@nlabrazi/nuxt-layer` | `3000` | Responsive web UI, SSR legal/contact pages, recording/upload UX, Tajwid & Hadith readers, `/api/health`, Android APK build pipeline. |
| **`api`** | FastAPI, Python 3.12 (`api/.python-version`), Faster-Whisper, RapidFuzz, PyTorch (CPU), SpeechBrain, Sentence-Transformers | `8000` | Audio validation & transcription (`/recognize`, `/hadith/transcribe`), passage matching, Tajwid & Quran content (`/tajwid`, `/quran/content`), Hadith hybrid search (`/hadith/search`), Supabase feedback & internal tafsir review (`/feedback`, `/internal/tafsir`), `/health`. |

---

<a id="built-with"></a>
### 🏗️ Built With

* [![Nuxt 4][Nuxt.js]][Nuxt-url]
* [![Vue 3][Vue.js]][Vue-url]
* [![TypeScript][TypeScript.js]][TypeScript-url]
* [![Capacitor][Capacitor.io]][Capacitor-url]
* [![FastAPI][FastAPI.io]][FastAPI-url]
* [![Python 3.12][Python.io]][Python-url]
* [![Docker][Docker.io]][Docker-url]
* [![Biome][Biome.js]][Biome-url]
* [![Vitest][Vitest.js]][Vitest-url]
* [![Playwright][Playwright.io]][Playwright-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- GETTING STARTED -->
<a id="getting-started"></a>
# ✅ Getting Started

<a id="prerequisites"></a>
### 📋 Prerequisites

- **Docker** & **Docker Compose**
- **Node.js 26** (for local frontend tooling/tests) and GitHub Packages authentication in `~/.npmrc` for `@nlabrazi/*` packages (`@nlabrazi:registry=https://npm.pkg.github.com/`)
- **Python 3.12** (see [`api/.python-version`](api/.python-version)) for local backend tests and scripts

<a id="installation"></a>
### 💻 Installation & Docker Compose

```bash
# Clone the repository
git clone https://github.com/nlabrazi/sawt-ai.git
cd sawt-ai

# Copy root and backend environment templates
cp .env.example .env
cp api/.env.example api/.env

# Start both services (UI on http://localhost:3000, API on http://localhost:8000)
docker compose up --build
```

The `ui` development container checks its mounted `node_modules` volume at startup (`[ -x node_modules/.bin/nuxt ] || npm ci`) and keeps `.nuxt` in a dedicated named volume (`ui_nuxt`) to avoid permission conflicts with host builds. After modifying [`ui/Dockerfile`](ui/Dockerfile), rebuild only the UI service:

```bash
docker compose up -d --build --no-deps ui
```

The production Docker builds (`ui/Dockerfile` target `prod` with BuildKit `npmrc` secret, and `api/Dockerfile` using CPU-only PyTorch wheels) are published automatically to GHCR by Jenkins.

<a id="web-usage"></a>
### ▶️ Web Usage & Audio Policy

1. Open `http://localhost:3000`.
2. Press the central microphone button once to start recording.
3. Recite a Quran passage, then press the same button again to stop and analyze (or upload an existing audio file).
4. The UI sends the completed audio to `POST /recognize` on the API and receives:
   - Arabic transcription
   - A confirmed Quran passage when evidence is sufficient
   - An explicitly labelled proposal when two neighbouring passages remain plausible
   - Imam predictions if enabled and mounted under `./training`

Non-Quranic French speech, conversations, songs, silence, and uncertain audio return no Quran passage rather than a low-confidence guess. The app never listens continuously: recording stops on the second press or at the 90-second safety limit.

#### Local Technical Notes
- **API healthcheck**: `GET http://localhost:8000/health` (reports imam detection, upload policy, and detection policy).
- **UI healthcheck**: `GET http://localhost:3000/api/health` (provided by `@nlabrazi/nuxt-layer`).
- **Supported audio formats**: `wav`, `mp3`, `m4a`, `ogg`, `webm`.
- **Upload limits**: `12 MB` max file size, `90 seconds` max duration for Quran recognition (`30 seconds` in UI / `31 seconds` server tolerance for Hadith voice search).
- **Privacy**: Temporary uploaded audio is deleted at the end of every request (on both success and failure).

<a id="android"></a>
### 📱 Android App (Capacitor Beta)

An Android beta wraps the Nuxt UI with **Capacitor 8** (`@capacitor/android`) and connects to the same FastAPI backend over HTTPS (with Umami disabled automatically for Android builds). A download link is exposed on the web UI (`NUXT_PUBLIC_ANDROID_DOWNLOAD_URL`).

See [`ui/ANDROID.md`](ui/ANDROID.md) for signed APK/AAB builds (`npm run android:release`, `npm run android:bundle`, `npm run android:publish`), keystore management, and distribution instructions.

<a id="hadith-search"></a>
### 🔎 Hadith Search (Text & Voice Beta)

Hadith search is available in the **Hadiths** mode of the Nuxt interface (Beta). Type a French subject or press the microphone next to the search bar (e.g., *"Trouve-moi le ou les hadiths qui parlent du mariage"*). Recording stops on press or after 30 seconds, inserts the recognized French sentence into the search bar for optional editing, and queries `POST /hadith/search` (`limit: 3`). Texts come strictly from **HadeethEnc** and are never generated.

#### Voice Transcription Flow (`POST /hadith/transcribe`)
- Reuses the loaded Whisper model with `language="fr"` and voice activity detection, sharing upload validation and the `MAX_CONCURRENT_INFERENCES` (default `2`) budget with Quran recognition.
- Returns `{ "query": "..." }`; transcribed text is never logged, and temporary audio is deleted immediately.
- Leaving Hadith mode stops the microphone, cancels pending transcription/search requests, and discards late responses.

| HTTP Status | Meaning |
| :--- | :--- |
| `400` | Empty audio file |
| `413` | File size (12 MB) or duration (31s) limit exceeded |
| `415` | Unsupported file signature or undecodable audio |
| `422` | Missing file, no usable spoken query, or query longer than 300 characters |
| `503` | Transcription model unavailable or inference failed |

#### Building & Operating the Hadith Index

Short subjects (up to three words after stripping recognized request prefixes) use exact keyword matching (with singular/plural variants, accent-sensitive) across French titles, texts, and explanations. Longer phrases and negations use E5-base (`intfloat/multilingual-e5-base` / `multi_context`) semantic retrieval.

```bash
# Build the E5-base / multi_context index inside the API container
docker compose exec api python scripts/build_hadith_index.py

# Or upgrade an existing index's metadata from its cached source records without re-encoding
docker compose exec api python scripts/build_hadith_index.py --upgrade-search-documents
docker compose restart api

# Try the API search policy from the CLI
bash api/scripts/search_hadith.sh "Je cherche le hadith sur la colère"
```

#### Production VPS Mount for Hadith Index Artifacts

`hadith_index.npz` and `hadith_index_meta.json` (metadata schema 2 with `search_documents`) are local artifacts excluded from Git and Docker images. On the VPS (`/srv/apps/sawt-ai`), store both validated files in `/srv/apps/sawt-ai/data/hadith` outside the Git checkout and mount them read-only into `sawt-api`:

```yaml
    environment:
      HADITH_INDEX_PATH: /app/data/hadith/hadith_index.npz
      HADITH_INDEX_META_PATH: /app/data/hadith/hadith_index_meta.json
    volumes:
      - type: bind
        source: ./data/hadith
        target: /app/data/hadith
        read_only: true
        bind:
          create_host_path: false
```

Apply with `docker compose config --quiet && docker compose up -d --no-build sawt-api` (a plain restart does not apply new mounts/env), then validate the loaded artifacts:

```bash
docker exec -i sawt-api python - <<'PY'
from app.core.hadith_config import HadithConfig
from app.services.hadith_index import load_index, load_search_documents

config = HadithConfig.from_env()
load_index(config)
print(len(load_search_documents(config)), "validated search documents")
PY
```

See [`api/evaluation/HADITH_SEARCH.md`](api/evaluation/HADITH_SEARCH.md) for the official HadeethEnc corpus evaluation, E5 comparisons, and human review guidelines.

<a id="quran-content-tafsir"></a>
### 📖 French Translation & Tafsir Workflow

- **Tajwid Loading Order**: Local snapshot (`TAJWID_DATA_PATH`) → backup URL (`TAJWID_BACKUP_URL`, e.g. public Supabase Storage JSON) → external AlQuran Cloud API.
- **French Translation Pilot (`GET /quran/content`)**: Reads local QuranEnc (Rachid Maach) snapshots (`QURAN_TRANSLATION_PATH`) grouped by ayah alongside verified tafsirs only. If tafsir storage is unavailable, the route degrades gracefully with `tafsir_status: unavailable` while keeping recognition and Tajwid functional.
- **Supabase Tafsir Storage & Internal Review (`/internal/tafsir`)**: Install [`supabase/tafsir_entries.sql`](supabase/tafsir_entries.sql) before importing snapshots. Set `TAFSIR_REVIEW_PASSWORD` in the backend environment to enable the password-protected review UI (`/internal/tafsir`, excluded from Umami and served with `Cache-Control: no-store` and `X-Robots-Tag: noindex, nofollow`).
- **Offline Pilot Scripts**: `import_tafsir_sources.py` (Quran Foundation Content Sync via `QF_CLIENT_ID`, `QF_CLIENT_SECRET`, `QF_ENV`) and `generate_tafsir_fr.py` (resumable DeepL batch drafts with `--dry-run`, `DEEPL_API_KEY` backend-only; never triggered by live requests).
- Full workflow details live in [`api/docs/quran_content.md`](api/docs/quran_content.md).

<a id="public-pages-contact"></a>
### 📄 Public Pages & Contact Form

Server-rendered public pages (`/legal-notice`, `/terms-of-service`, `/contact`) are linked from the footer and remain readable without JavaScript. Privacy details live at `/legal-notice#privacy`, with HTTP 301 redirects from `/privacy-policy` and `/privacy-policy/`.

- Publisher metadata and default contact email live in [`ui/app/content/legal.ts`](ui/app/content/legal.ts) (overridable with `NUXT_PUBLIC_CONTACT_EMAIL`).
- The contact form posts directly from the browser to **Web3Forms** with lazy-loaded **hCaptcha** (using Web3Forms' free site key). Configure `NUXT_PUBLIC_CONTACT_EMAIL` and `NUXT_PUBLIC_WEB3FORMS_ACCESS_KEY` in the **root `.env`** file (see [`.env.example`](.env.example)), then recreate `ui`:
  ```bash
  docker compose up -d --force-recreate --no-deps ui
  ```
- Without a Web3Forms key, the form disables cleanly while keeping direct email contact accessible.

<a id="environment-variables"></a>
### 🌍 Environment Variables

#### Frontend (root [`.env.example`](.env.example))

```dotenv
NUXT_PUBLIC_CONTACT_EMAIL=na.labrazi@gmail.com
NUXT_PUBLIC_WEB3FORMS_ACCESS_KEY=
# NUXT_PUBLIC_API_BASE_URL=https://api.sawt-ai.nabster.dev
# NUXT_PUBLIC_ANDROID_DOWNLOAD_URL=/downloads/sawt-ai-android.apk
```

Set `NUXT_PUBLIC_SITE_URL` in production (without a trailing slash, e.g. `https://sawt-ai.nabster.dev`) so Open Graph, canonical links, and JSON-LD structured data resolve to absolute URLs.

#### Backend ([`api/.env.example`](api/.env.example))

```dotenv
ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
WHISPER_MODEL_NAME=turbo
QURAN_VERSETS_PATH=/app/assets/quran_versets.json
QURAN_TRANSLATION_PATH=
TAJWID_DATA_PATH=
TAJWID_BACKUP_URL=
IMAM_MODEL_PATH=/training/artifacts/models/imam_ecapa_v2/best_model.pt
SUPABASE_URL=
SUPABASE_API_KEY=
SUPABASE_FEEDBACK_TABLE=feedbacks
TAFSIR_REVIEW_PASSWORD=
HADEETHENC_BASE_URL=https://hadeethenc.com/api/v1
HADITH_LANGUAGE=fr
HADITH_EMBEDDING_MODEL=intfloat/multilingual-e5-base
HADITH_INDEX_STRATEGY=multi_context
HADITH_INDEX_PATH=/app/assets/hadith_index.npz
HADITH_INDEX_META_PATH=/app/assets/hadith_index_meta.json
```

> **Security notes:** List each trusted origin explicitly in `ALLOWED_ORIGINS` (avoid wildcards with credentials). Use the Supabase **Project URL** for `SUPABASE_URL` (not the Postgres DSN) and a server-side key (`service_role` or `sb_secret`) for `SUPABASE_API_KEY` — never `anon` or `sb_publishable`. Keep `TAFSIR_REVIEW_PASSWORD`, `DEEPL_API_KEY`, and `QF_*` strictly in the backend environment.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- TESTS & CI/CD -->
<a id="tests"></a>
# 🧪 Tests, Benchmarks & CI/CD

### 🔬 Backend API Tests (`pytest`, 85% coverage threshold)

Configured in [`api/pytest.ini`](api/pytest.ini) (`--cov=app --cov-fail-under=85`):

```bash
python3 -m venv api/.venv
api/.venv/bin/pip install -r api/requirements-test.txt
api/.venv/bin/pytest -c api/pytest.ini api/tests
```

### ⚡ Frontend Lint, Typecheck & Unit Tests (Biome + Vitest, 80% line threshold)

Configured with `@nlabrazi/config-biome` and `@nlabrazi/config-vitest` ([`ui/vitest.config.ts`](ui/vitest.config.ts)):

```bash
cd ui
npm run check
npm run typecheck
npm test
npm run test:coverage
```

### 🎭 Frontend End-to-End Tests (Playwright)

Playwright tests under `ui/tests/e2e/` cover landing, navigation, recognition, verse details & Tajwid, Quran content, Hadith text/voice search, internal tafsir review, legal/contact pages, motion, and Android download link. In CI, the suite runs parallelized against the built Nitro server ([`ui/playwright.config.ts`](ui/playwright.config.ts)):

```bash
cd ui
npm run test:e2e
npm run test:e2e:ui
npm run test:e2e:report

# Or run inside the official Playwright Docker image
docker run --rm --ipc=host -e CI=true -w /workspace/ui \
  -v "$(pwd)":/workspace \
  mcr.microsoft.com/playwright:v1.63.0-noble \
  bash -c "npm ci && npm run test:e2e"
```

### 📊 Quality Benchmarks

```bash
# Verse detection text-matching benchmark (api/evaluation/verse_detection_corpus.json)
api/.venv/bin/python api/scripts/evaluate_verse_detection.py

# End-to-end audio smoke benchmark (see api/evaluation/AUDIO_BENCHMARK.md)
api/.venv/bin/python api/scripts/build_audio_evaluation_corpus.py
docker compose exec api python scripts/evaluate_audio_recognition.py
```

See [`api/evaluation/AUDIO_BENCHMARK.md`](api/evaluation/AUDIO_BENCHMARK.md) for offline model setup, SNR noise variants, private recitation consent rules, and release gates.

### 🚀 Continuous Integration & Renovate

The Jenkins pipeline ([`Jenkinsfile`](Jenkinsfile)) uses `nabster-ci`:
1. **Parallel CI Checks**:
   - **Backend (`python:3.12-slim`)**: `pytest -c pytest.ini` enforcing the 85% coverage threshold.
   - **Frontend (`node:26`)**: `npmCi`, `npm run check`, `npm test` (80% line coverage threshold), and `npm run build`.
2. **Frontend E2E (`mcr.microsoft.com/playwright:v1.63.0-noble`)**: Parallel Playwright execution against the built Nitro server, archiving HTML reports and traces.
3. **Docker Build & Push (GHCR)**: Publishes `sawt-ai-api` (CPU-only PyTorch wheels) and `sawt-ai-ui` (`target: 'prod'` with BuildKit `npmrc` secret).
4. **Notifications & Dependency Updates**: Telegram status notifications via `notifyTelegram`, and automated dependency updates via **Renovate** ([`renovate.json`](renovate.json)) targeting `staging`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<!-- CONTRIBUTING -->
<a id="contributing"></a>
# 🙌 Contributing

This is a proprietary repository. External contributions and Pull Requests are not accepted.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
<a id="license"></a>
### 📄 License

This project is proprietary software (**All Rights Reserved**). See [`LICENSE`](LICENSE) for full terms.

> **Third-Party Assets & Components:** Brand icons reused in the Contact page come from Font Awesome Free by Fonticons, Inc. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Quranic translations, Tajwid data, and Hadith texts originate from their respective public sources (QuranEnc, AlQuran Cloud, HadeethEnc) and remain subject to their respective terms.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
<a id="contact"></a>
### 📬 Contact

- 💼 [LinkedIn][linkedin-url]
- 🛟 [Support & Bug Reports][issues-url]
- 📧 [Contact Sawt-AI](https://sawt-ai.nabster.dev/contact)
- 🌐 [Portfolio](https://www.nabster.dev/)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/nlabrazi/sawt-ai.svg?style=for-the-badge
[contributors-url]: https://github.com/nlabrazi/sawt-ai/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/nlabrazi/sawt-ai.svg?style=for-the-badge
[forks-url]: https://github.com/nlabrazi/sawt-ai/network/members
[stars-shield]: https://img.shields.io/github/stars/nlabrazi/sawt-ai.svg?style=for-the-badge
[stars-url]: https://github.com/nlabrazi/sawt-ai/stargazers
[issues-shield]: https://img.shields.io/github/issues/nlabrazi/sawt-ai.svg?style=for-the-badge
[issues-url]: https://github.com/nlabrazi/sawt-ai/issues
[license-shield]: https://img.shields.io/badge/license-Proprietary-red?style=for-the-badge
[license-url]: LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/nabil-labrazi/
[Nuxt.js]: https://img.shields.io/badge/Nuxt%204-00DC82?style=for-the-badge&logo=nuxtdotjs&logoColor=white
[Nuxt-url]: https://nuxt.com/
[Vue.js]: https://img.shields.io/badge/Vue%203-4FC08D?style=for-the-badge&logo=vuedotjs&logoColor=white
[Vue-url]: https://vuejs.org/
[TypeScript.js]: https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white
[TypeScript-url]: https://www.typescriptlang.org/
[Capacitor.io]: https://img.shields.io/badge/Capacitor%208-119EFF?style=for-the-badge&logo=capacitor&logoColor=white
[Capacitor-url]: https://capacitorjs.com/
[FastAPI.io]: https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white
[FastAPI-url]: https://fastapi.tiangolo.com/
[Python.io]: https://img.shields.io/badge/Python%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[Docker.io]: https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white
[Docker-url]: https://www.docker.com/
[Biome.js]: https://img.shields.io/badge/Biome-60A5FA?style=for-the-badge&logo=biome&logoColor=white
[Biome-url]: https://biomejs.dev/
[Vitest.js]: https://img.shields.io/badge/Vitest-6E9F18?style=for-the-badge&logo=vitest&logoColor=white
[Vitest-url]: https://vitest.dev/
[Playwright.io]: https://img.shields.io/badge/Playwright-2EAD33?style=for-the-badge&logo=playwright&logoColor=white
[Playwright-url]: https://playwright.dev/
