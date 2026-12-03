<script setup lang="ts">
import { Mic, Search, Square } from '@lucide/vue'
import { defineAsyncComponent, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import HadithResultCard from '~/components/HadithResultCard.vue'
import MotionReveal from '~/components/MotionReveal.vue'
import { useAndroidBackHandler } from '~/composables/useAndroidBackHandler'
import type { useHadithSearch } from '~/composables/useHadithSearch'
import { useHadithVoiceSearch } from '~/composables/useHadithVoiceSearch'
import type { HadithResult } from '~/types/hadith'

const HadithDetailsDialog = defineAsyncComponent(
  () => import('~/components/HadithDetailsDialog.vue'),
)
const props = defineProps<{ searchState: ReturnType<typeof useHadithSearch> }>()
const { query, response, loading, transcribing, error, validationError, search, cancel } =
  props.searchState
const {
  isRecording,
  isFinalizingRecording,
  recordingSeconds,
  maxRecordingSeconds,
  starting,
  busy: voiceBusy,
  error: voiceError,
  toggle: toggleVoice,
  cancel: cancelVoice,
} = useHadithVoiceSearch(props.searchState)

function submitSearch() {
  if (!voiceBusy.value && !transcribing.value) void search()
}

const selected = ref<HadithResult | null>(null)
const resultsTitle = ref<HTMLElement | null>(null)
useAndroidBackHandler(() => {
  if (voiceBusy.value) {
    cancelVoice()
    return true
  }
  if (loading.value) {
    cancel()
    return true
  }
  return false
})

watch(response, async (value) => {
  if (!value) return
  await nextTick()
  resultsTitle.value?.focus({ preventScroll: true })
})

onBeforeUnmount(() => {
  selected.value = null
  cancelVoice()
})
</script>

<template>
  <section class="hadith-screen" :class="{ 'is-idle': !loading && !response && !error }" aria-labelledby="hadith-title">
    <div class="search-shell">
      <MotionReveal class="search-intro">
        <h1 id="hadith-title">Retrouvez un hadith</h1>
        <p>Un sujet, quelques mots ou un extrait.</p>
      </MotionReveal>
      <form class="search-form" novalidate @submit.prevent="submitSearch">
        <label for="hadith-query" class="sr-only">Que recherchez-vous ?</label>
        <div class="search-controls">
          <input id="hadith-query" v-model="query" type="search" :disabled="voiceBusy || transcribing" maxlength="300" placeholder="Rechercher un hadith" enterkeyhint="search" :aria-invalid="!!validationError" :aria-describedby="validationError ? 'hadith-query-error' : undefined" @input="validationError = null" />
          <button class="microphone-button" :class="{ 'is-recording': isRecording }" type="button" :disabled="loading || starting || isFinalizingRecording" :aria-pressed="isRecording" :aria-label="isRecording ? 'Arrêter et rechercher' : 'Rechercher par la voix'" @click="toggleVoice">
            <Square v-if="isRecording" :size="18" aria-hidden="true" /><Mic v-else :size="20" aria-hidden="true" />
          </button>
          <button class="search-button" type="submit" :disabled="loading || voiceBusy">
            <Search :size="20" aria-hidden="true" /><span class="sr-only">{{ loading ? 'Recherche…' : 'Rechercher' }}</span>
          </button>
        </div>
        <div v-if="voiceBusy" class="voice-status" role="status">
          <span v-if="starting">Autorisez l’accès au microphone…</span>
          <span v-else-if="isFinalizingRecording">Préparation de l’enregistrement…</span>
          <span v-else>Écoute en cours · {{ recordingSeconds }} / {{ maxRecordingSeconds }} s</span>
          <button type="button" @click="cancelVoice">Annuler l’enregistrement</button>
        </div>
        <p v-if="voiceError" class="validation-error" role="alert">{{ voiceError }}</p>
        <p v-if="validationError" id="hadith-query-error" class="validation-error" role="alert">{{ validationError }}</p>
      </form>
    </div>
    <div class="search-feedback sr-only" role="status" aria-live="polite" aria-atomic="true">
      <span v-if="transcribing">Transcription de votre demande…</span>
      <span v-else-if="loading">Recherche des hadiths en cours…</span>
      <span v-else-if="response">{{ response.results.length }} proposition{{ response.results.length === 1 ? '' : 's' }} disponible{{ response.results.length === 1 ? '' : 's' }}.</span>
    </div>
    <div v-if="loading" class="loading-panel" :aria-busy="true">
      <div class="loading-copy"><span class="loading-dot" aria-hidden="true" /><p>{{ transcribing ? 'Transcription de votre demande…' : 'Recherche en cours…' }}</p><button type="button" @click="cancel">Annuler</button></div>
      <div v-for="position in 3" :key="position" class="skeleton-card" aria-hidden="true"><span /><span /><span /></div>
    </div>
    <div v-else-if="error" class="status-panel" role="alert">
      <h2>La recherche n’a pas abouti</h2><p>{{ error }}</p>
      <button type="button" @click="search">Réessayer</button>
    </div>
    <section v-else-if="response" class="results" aria-labelledby="hadith-results-title">
      <div class="results-heading"><h2 id="hadith-results-title" ref="resultsTitle" tabindex="-1">Hadiths proposés</h2><p>Pour « {{ response.query }} »</p></div>
      <div v-if="!response.results.length" class="empty-state">
        <p v-if="response.search_mode === 'keywords'">Aucun résultat pour ces mots-clés dans la collection française indexée. Essayez un autre mot ou décrivez le hadith dans une phrase.</p>
        <p v-else>Aucun résultat exploitable n’a été retourné. Essayez une autre formulation.</p>
        <a href="https://hadeethenc.com/fr" target="_blank" rel="noopener noreferrer">Consulter la collection HadeethEnc <span class="sr-only">(nouvel onglet)</span></a>
      </div>
      <MotionReveal v-for="(hadith, index) in response.results" :key="hadith.id" :delay="Math.min(index * 0.07, 0.35)"><HadithResultCard :hadith="hadith" :position="index + 1" @read="selected = $event" /></MotionReveal>
      <details class="result-context">
        <summary>À propos des résultats <span class="beta-badge">Bêta</span></summary>
        <p class="search-method" v-if="response.search_mode === 'keywords'">Recherche par mots-clés<span v-if="response.search_terms.length"> : {{ response.search_terms.map(term => `« ${term} »`).join(', ') }}</span>.<br />Chaque résultat contient ces mots, au singulier ou au pluriel, dans son titre, son texte ou son explication en français.</p>
        <p class="search-method" v-else>Recherche par sens. Les propositions peuvent être proches du sujet sans répondre exactement à votre demande.</p>
        <p class="source-note">Collection HadeethEnc · Vérifiez le texte et sa source.</p>
      </details>
    </section>
    <HadithDetailsDialog v-if="selected" :hadith="selected" @close="selected = null" />
  </section>
</template>

<style scoped>
.hadith-screen {
  flex: 1;
  display: flex;
  flex-direction: column;
  width: min(100%, 780px);
  margin: 0 auto;
  padding: 48px 20px 32px;
}

.hadith-screen.is-idle {
  justify-content: center;
}

.search-shell {
  width: min(100%, 620px);
  margin-inline: auto;
}

.search-intro p {
  margin: 16px 0 0;
  color: var(--sawt-ink-soft, #c4dcd4);
  font-size: 15px;
  line-height: 1.6;
}

.search-intro {
  margin: 0 0 28px;
  text-align: center;
}

h1 {
  margin: 0;
  color: var(--sawt-ink, #f6f2e8);
  font-size: clamp(28px, 4vw, 40px);
  line-height: 1.1;
  letter-spacing: -.045em;
}

.search-form {
  width: 100%;
}

.search-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px;
  border: 1px solid rgba(230, 194, 116, 0.26);
  border-radius: 18px;
  background: rgba(7, 41, 36, 0.88);
  box-shadow: inset 0 1px 0 rgba(246, 228, 184, 0.06);
}

.search-controls:focus-within {
  border-color: var(--sawt-aqua, #2ce0c2);
}

input {
  flex: 1;
  min-width: 0;
  min-height: 52px;
  padding: 14px;
  border: 0;
  border-radius: 12px;
  background: transparent;
  color: var(--sawt-ink, #f6f2e8);
  font: inherit;
  font-size: 16px;
}

input::placeholder {
  color: var(--sawt-ink-muted, #8ab0a4);
}

.search-controls:has(input[aria-invalid='true']) {
  border-color: #f4a2a2;
}

button {
  min-height: 44px;
  border: 1px solid rgba(230, 194, 116, 0.26);
  border-radius: 12px;
  background: #0c3d36;
  color: var(--sawt-gold-light, #f6e4b8);
  padding: 10px 14px;
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}

button:disabled {
  opacity: .6;
  cursor: default;
}

.search-button, .microphone-button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  width: 48px;
  height: 48px;
  padding: 0;
  background: linear-gradient(135deg, #138573, #0b5a4f);
  border-color: rgba(230, 194, 116, 0.45);
  color: #fcfaf4;
  font-weight: 600;
}

.microphone-button {
  background: #0b3932;
  border-color: rgba(230, 194, 116, 0.26);
  color: var(--sawt-gold-light, #f6e4b8);
}

.microphone-button.is-recording {
  background: #9f2737;
  border-color: #f4a2a2;
  color: #fff;
}

.voice-status {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
  color: var(--sawt-ink-soft, #c4dcd4);
  font-size: 14px;
}

.search-button:hover:not(:disabled) {
  background: linear-gradient(135deg, #179884, #0d6b5d);
}

input:focus-visible, button:focus-visible {
  outline: 2px solid var(--sawt-focus, #5ef0d6);
  outline-offset: 3px;
}

.validation-error {
  color: #fca5a5;
  font-size: 14px;
}

.results, .loading-panel {
  display: grid;
  gap: 16px;
  margin-top: 28px;
}

.results-heading h2 {
  margin: 0;
  color: var(--sawt-ink, #f6f2e8);
  font-size: 22px;
}

.results-heading p {
  color: var(--sawt-ink-muted, #8ab0a4);
  font-size: 14px;
  overflow-wrap: anywhere;
}

.result-context {
  color: var(--sawt-ink-muted, #8ab0a4);
  font-size: 12px;
}

.result-context summary {
  display: flex;
  align-items: center;
  gap: 8px;
  width: fit-content;
  min-height: 44px;
  cursor: pointer;
  list-style: none;
}

.result-context summary::before {
  content: '+';
  font-size: 16px;
}

.result-context[open] summary::before {
  content: '−';
}

.result-context summary:focus-visible {
  outline: 2px solid var(--sawt-focus, #5ef0d6);
  outline-offset: 3px;
}

.beta-badge {
  padding: 2px 6px;
  border: 1px solid rgba(230, 194, 116, 0.34);
  border-radius: 6px;
  color: var(--sawt-gold-light, #f6e4b8);
  font-size: 10px;
}

.source-note {
  margin: 10px 0 0;
  line-height: 1.7;
}

.search-method {
  margin: 0;
  color: var(--sawt-ink-soft, #c4dcd4);
  font-size: 13px;
  line-height: 1.7;
  overflow-wrap: anywhere;
}

.empty-state p {
  margin: 0 0 12px;
}

.empty-state a {
  display: inline-block;
  padding: 8px 0;
  color: var(--sawt-gold, #e6c274);
  text-underline-offset: 3px;
}

.empty-state a:focus-visible {
  outline: 2px solid var(--sawt-focus, #5ef0d6);
  outline-offset: 3px;
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
  border: 0;
}

.status-panel, .empty-state {
  padding: 22px;
  border: 1px solid rgba(230, 194, 116, 0.22);
  border-radius: 18px;
  background: rgba(8, 43, 38, 0.85);
  color: var(--sawt-ink-soft, #c4dcd4);
  line-height: 1.7;
}

.status-panel h2 {
  margin: 0;
  font-size: 20px;
  color: #f0d4d4;
}

.loading-copy {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--sawt-ink-soft, #c4dcd4);
  font-size: 14px;
}

.loading-copy p {
  flex: 1;
  line-height: 1.6;
}

.loading-dot {
  width: 8px;
  height: 8px;
  flex-shrink: 0;
  border-radius: 50%;
  background: var(--sawt-aqua, #2ce0c2);
  animation: pulse 1.4s ease-in-out infinite;
}

.skeleton-card {
  padding: 24px;
  border: 1px solid rgba(230, 194, 116, 0.16);
  border-radius: 22px;
  background: rgba(7, 41, 36, 0.78);
}

.skeleton-card span {
  display: block;
  height: 14px;
  margin-bottom: 16px;
  border-radius: 5px;
  background: rgba(20, 82, 73, 0.72);
  animation: pulse 1.4s ease-in-out infinite;
}

.skeleton-card span:first-child {
  width: 65%;
  height: 20px;
}

.skeleton-card span:last-child {
  width: 45%;
  margin-bottom: 0;
}

@keyframes pulse {
  50% {
    opacity: .45;
  }
}

@media (max-width: 640px) {
  .hadith-screen {
    padding: 36px 16px 24px;
  }
  .loading-copy {
    flex-wrap: wrap;
  }
}

@media (prefers-reduced-motion: reduce) {
  .loading-dot, .skeleton-card span {
    animation: none;
  }
}
</style>
