# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Align web UI and Android native splash/theme palette with the deep emerald, champagne gold, and acoustic aqua artwork

## [v1.16.0] - 2026-11-26

### Added

- Adopt @nlabrazi/nuxt-layer for Umami analytics with /internal exclusion and /api/health

## [v1.15.12] - 2026-11-25

### Fixed

- Use built Nitro server in CI, fix Nuxt 4.7 dialog collisions, and parallelize suite

## [v1.15.11] - 2026-11-24

### Changed

- Remove unnecessary line breaks in extends configuration

## [v1.15.10] - 2026-11-24

### Changed

- Update dependencies and renovate configuration

## [v1.15.9] - 2026-11-23

### Changed

- Use prod Nuxt build, CPU-only PyTorch wheels, and parallel CI stages

## [v1.15.8] - 2026-11-23

### Changed

- Clear stale .nuxt-e2e lock and set NUXT_IGNORE_LOCK=1 in Jenkins
- Build and publish sawt-ai-api and sawt-ai-ui images to GHCR

## [v1.15.7] - 2026-11-22

### Security

- Mount npmrc BuildKit secret for @nlabrazi GitHub Packages

## [v1.15.6] - 2026-11-20

### Changed

- Update dependencies
- Update config-vitest dependency to v0.2.2
- Increase test coverage thresholds for api and ui
- Add comprehensive tests for recognition flow with deferred operations and error handling
- Add comprehensive tests for feedback store and imam prediction service

## [v1.15.5] - 2026-11-18

### Changed

- Add code coverage configuration for api and ui

## [v1.15.4] - 2026-11-15

### Changed

- Update dependencies in package.json and package-lock.json
- Update renovate configuration with npm registry
- Remove renovate PR notification stage
- Update CI pipeline and dependencies for frontend and backend
- Update biome to 2.6.7 and refactor test assertions
- Update gradle to v9
- Update dependency motion-dom to v14
- Update dependency librosa to v1
- Update dependency motion-dom to v13.5.1
- Update dependency vue-router to v4.6.5
- Update node.js to v26
- Update python docker tag to v3.15
- Update dependency uvicorn to v0.54.0
- Update dependency torchaudio to v2.11.1
- Update dependency motion-v to v2.12.0
- Update dependency motion-utils to v13.5.0
- Update dependency librosa to v0.11.0
- Update dependency huggingface_hub to v0.36.2
- Update dependency happy-dom to v20.14.6
- Update dependency faster-whisper to v1.2.1
- Update dependency ctranslate2 to v4.9.0
- Update dependency @lucide/vue to v1.72.0
- Update dependency @biomejs/biome to v2.6.7
- Update capacitor monorepo to v8.6.2
- Update gradle to v8.14.7
- Update dependency vue to v3.5.45
- Update dependency vitest to v4.1.12
- Update dependency python-multipart to v0.0.33
- Update dependency @vitejs/plugin-vue to v6.0.11
- Update proguard configuration for release build
- Add missing transcription request options check and improve color validation

### Fixed

- Update dependency com.android.tools.build:gradle to v9
- Update dependency androidx.appcompat:appcompat to v1.8.0
- Update dependency com.android.tools.build:gradle to v8.13.2

## [v1.15.3] - 2026-11-13

### Changed

- Add renovate configuration file

## [v1.15.2] - 2026-10-15

### Changed

- Remove deprecated Dockerfile.vps

## [v1.15.1] - 2026-10-15

### Changed

- Remove deprecated Dockerfile.vps

## [v1.15.0] - 2026-10-14

### Added

- Redesign the Android download badge
- Show the published Android download on the homepage
- Offer signed Android beta downloads and installation guidance
- Add immersive fullscreen and Sawt launcher branding
- Handle back navigation and native link opening
- Handle microphone permissions and interrupted recordings

### Changed

- Shrink the Android badge and use Google Play colors
- Simplify the build and distribution guide
- Record beta deployment and rollback procedures
- Automate signed APK releases and download artifacts
- Add a separate Nuxt build for Android
- Initialize Capacitor and the native Android project

### Fixed

- Sync Docker dependencies and isolate the Nuxt cache
- Isolate Nuxt caches and prepare TypeScript project references
- Update compatible dependencies to resolve critical advisories

## [v1.14.1] - 2026-10-08

### Changed

- Format component imports and contact captcha logic for better readability

## [v1.14.0] - 2026-10-08

### Added

- Add contact form with Web3Forms integration and legal pages
- Add privacy policy and terms of service pages with tests
- Add Quran Foundation tafsir source import functionality
- Add progress tracking for tafsir generation with DeepL
- Add manual French tafsir generation with DeepL
- Expose verified tafsir and French translations through API
- Add quran content endpoint with verified tafsirs
- Implement password-protected tafsir review interface with internal routes
- Add french tafsir storage and review operations
- Add French tafsir import functionality with draft validation
- Add tafsir source identification and validation
- Add French translation service and integration
- Add quran translation and tafsir schemas with validation

### Changed

- Update documentation for pilot workflow and test coverage

## [v1.13.0] - 2026-10-05

### Added

- Add audio enhancement service for noise reduction and voice isolation
- Enable web audio speech enhancement and noise suppression constraints

### Fixed

- Rescue noisy recitations and preserve speech with audio enhancement

## [v1.12.0] - 2026-10-02

### Added

- Search by microphone with editable transcription
- Transcribe French voice queries for hadith search
- Add motion animations and transitions to app screens

### Changed

- Explain voice search, API limits and validation

### Fixed

- Recognize spoken singular and plural search requests

## [v1.11.1] - 2026-10-02

### Changed

- Update deployment documentation for hadith index files

## [v1.11.0] - 2026-10-01

### Added

- Add landing screen with navigation and FAQ
- Store visible source texts for keyword retrieval
- Integrate Quran and Hadith modes
- Add search and reading components
- Add typed search composable
- Add POST /hadith/search route
- Build multi-context index in build_hadith_index.py
- Add isolated search service
- Add semantic hadith index builder
- Add HadeethEnc client and hadith schemas
- Throttle concurrent inferences with semaphore, bound whisper threads and calibrate imam input duration

### Changed

- Document keyword search and metadata migration
- Update environment configuration and architecture notes for concurrency and audio streaming
- Cover browser search journey
- Cover search HTTP endpoint
- Record controlled E5 retrieval comparison
- Add reproducible retrieval diagnostics
- Isolate Quran recognition screen
- Support multi-embedding retrieval in HadithIndex
- Improve hadith document splitting with context preservation
- Remove unnecessary line breaks in useRecognitionFlow.spec.ts
- Remove unused audio probe dead code and standardize lucide-vue imports
- Align configuration and documentation
- Precompute and cache immutable Quran candidate texts and verse frequency structures
- Offload audio duration check from event loop and modernize HTTP clients with connection pooling
- Stream native recorder audio blob directly to API without client PCM transcoding

### Fixed

- Explain keyword matches and empty search results
- Require keyword evidence before returning results
- Make terminal search runnable and normalize request prefixes
- Use standard library urllib in feedback_store to avoid httpx runtime dependency
- Prevent mic and AudioContext leak on unmount and add timeout to getAudioDuration

## [v1.10.2] - 2026-09-24

### Changed

- Document playwright e2e tests and jenkins ci integration
- Add playwright e2e stage with official docker image
- Add end-to-end test suites for landing, recognition, and verse details
- Configure playwright testing infrastructure

## [v1.10.1] - 2026-09-20

### Changed

- Add rapidfuzz dependency for testing
- Use virtual environment for test dependencies
- Add Jenkinsfile for CI pipeline

## [v1.10.0] - 2026-07-22

### Added

- Benchmark turbo against large-v3
- Add conditional transcription fallback
- Return probable matches as labelled proposals
- Expose ranked Quran candidate evidence
- Add structured recognition decision logs

### Changed

- Record calibrated audio quality baseline
- Add noisy and hard-negative regression data
- Expose recognition decision metrics
- Skip redundant rescue for strong proposals
- Define real-audio collection protocol
- Make low Whisper confidence non-blocking

### Fixed

- Keep decision logs inside reports
- Rescue long noisy language conflicts safely
- Preserve audio quality warnings
- Calibrate probable proposal thresholds

## [v1.9.0] - 2026-07-15

### Added

- Explain rejected audio attempts
- Simplify Quran voice recognition flow

### Changed

- Gate multi-surah audio confidence
- Enforce measured audio release gates
- Add reproducible audio quality benchmark
- Explain the explicit recording flow
- Record measured audio quality baseline

### Fixed

- Stabilize long Quran transcription confidence
- Replace similarity scores with guidance
- Label ambiguous passages as proposals
- Lock recording while audio is prepared
- Preserve audio rejection guidance
- Screen audio before Quran transcription
- Infer supported Quran passage boundaries
- Keep recording until explicit stop
- Analyze complete uploaded audio
- Reject non-Quran audio before matching
- Rank complete Quran passages by evidence

## [v1.8.0] - 2026-07-13

### Added

- Add option to allow ambiguous results in verse detection
- Add progressive analysis step seconds to detection policy
- Implement progressive verse detection with duration tracking
- Add verse detection evaluation framework and benchmark
- Add Arabic VAD and improve segment filtering
- Add verse detection metadata and update recognition flow
- Add detection policy configuration and expose it in health endpoint
- Enhance verse detection with improved matching logic and acceptance criteria
- Implement ranked verse candidate matching with deduplication
- Implement sliding window technique for verse detection

### Changed

- Improve similarity scoring with weighted local and token scores
- Enhance arabic text normalization with tatweel removal and whitespace handling
- Add comprehensive tests for verse detection with representative candidates

## [v1.7.0] - 2026-07-11

### Added

- Add social sharing metadata and structured data for SEO

## [v1.6.2] - 2026-07-11

### Changed

- Replace icons and update feedback form accessibility

## [v1.6.1] - 2026-07-11

### Fixed

- Update verse transliteration format and transcription display

## [v1.6.0] - 2026-07-10

### Added

- Implement ayah number formatting and refactor tajwid components
- Enhance tajwid service to return structured ayah data

### Changed

- Update button styles and focus states
- Update tajwid colors and typography for better visual consistency

## [v1.5.0] - 2026-07-10

### Added

- Add tajwid legend component with rule visualization
- Add TajwidText component with token rendering and testing
- Implement tajwid parsing with tokenization and annotation handling
- Add tajwid rules utility with comprehensive metadata
- Add mini toast component and integrate into feedback form
- Replace svg icons with lucide-vue components and update styling
- Add imam detection beta badge and disable it by default
- Add keyboard navigation and focus management to dialog

### Changed

- Replace tajwid HTML parsing with token-based rendering
- Remove verse copy functionality and related components
- Replace SequenceMatcher with rapidfuzz for better performance

## [v1.4.0] - 2026-07-10

### Added

- Implement lazy loading for recognition result screen
- Implement async loading for verse details sheet
- Add screen transition animations to app
- Add detected verse text display and test
- Add error guidance for microphone and file uploads
- Add recording progress indicator

### Changed

- Update font configuration to use Amiri and Inter fonts
- Update feedback form with new validation and correction actions
- Restructure idle screen layout and update action buttons
- Improve loading step timing logic with dynamic delays
- Update loading steps for recognition flow
- Adjust spacing in recognition idle screen
- Adjust padding and margin values for better spacing consistency
- Conditionally enable devtools based on environment

## [v1.3.0] - 2026-05-02

### Added

- Add new components and composables for speech recognition UI

## [v1.2.0] - 2026-05-02

### Added

- Add api_logger.py and update main.py for logging API events and errors

## [v1.1.1] - 2026-04-27

### Changed

- Rename Dockerfile.railway to Dockerfile.vps

## [v1.1.0] - 2026-04-15

### Added

- Implement microphone recorder composable with improved error handling and more robust recording logic

## [v1.0.0] - 2026-04-14

### Added

- Add UI components and composables for speech recognition feature
- Add audio upload policy and related functionalities to the API
- Add feedback and tajwid routes, schemas, services
- Remove TAJWID_BACKUP_API_KEY logical for bucket
- Add Tajwid backup and cache warmup to main.py
- Add TAJWID_DATA_PATH to .env.example and tajwid service for local snapshot support
- Add Imam prediction service and health endpoint
- Add typing and error handling to ImamPredictionService
- Add audio file format support for RecognitionIdleScreen component
- Add Supabase configuration to the project
- Add CORS configuration with explicit origin allowlist
- Ajout de la prise en charge des formats audio WAV, MP3 et MP4 dans le routeur recognize.py
- Add AbortController and related functions to useRecognition composable for better control over asynchronous operations
- Add microphone recorder composable and related tests
- Split the project into two services (ui and api)

### Changed

- Refactoring useTajwid and useRecognitionFlow composables to improve caching strategy
- Normalize Arabic characters in utils functions
- Refactor model loader and verse detection service to use QuranVerseCandidate objects for faster matching

## [v0.4.2] - 2026-03-22

### Changed

- Refactoring Dockerfile and RecognitionIdleScreen.vue for better model management

## [v0.4.1] - 2026-03-22

### Changed

- Refactoring and adding logging to services

## [v0.4.0] - 2026-03-18

### Added

- Add audio file processing and inference pipeline services

## [v0.3.1] - 2026-03-18

### Changed

- Refactoring netlify.toml file

## [v0.3.0] - 2026-03-18

### Added

- Add form data to recognize API endpoint
- Copy model for railway config
- Fix toml for Netlify deployment

### Fixed

- Config dockerfile for railway with good path api/
- Path config docker for railway

## [v0.2.0] - 2026-03-17

### Added

- Add Dockerfiles and .env.example for development setup

## [v0.1.0] - 2026-03-16

### Added

- Add model_loader.py, imam_prediction_service.py and inference_pipeline.py files
- Ajout de nouvelles routes pour le service tajwid
- Add new features and improvements to the Sawt-AI repository
- Feedback feature into feedback.jsonl file + remove python cache files
- Add new composable useRecognitionFlow for better state management in recognition flow
- Refactor UI for a single screen state Sawt AI app
- Add new API endpoint for speech recognition

### Changed

- Refactoring of model_loader and imam_prediction_service
- Normalize recognize response format
- Load models once at startup
- First commit

### Fixed

- Remove stale feedback data from feedback.jsonl
