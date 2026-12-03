<script setup lang="ts">
import { ThumbsDown, ThumbsUp } from '@lucide/vue'
import { computed, ref, watch } from 'vue'

import MiniToast from '~/components/MiniToast.vue'
import { useFeedback } from '~/composables/useFeedback'
import { useMiniToast } from '~/composables/useMiniToast'
import type { RecognizeResponse } from '~/composables/useRecognition'
import { useSurahOptions } from '~/composables/useSurahOptions'

const props = defineProps<{
  result: RecognizeResponse
}>()

const emit = defineEmits<{
  completed: []
}>()

const feedbackSent = ref(false)
const showCorrectionForm = ref(false)
const selectedSurahId = ref<number | null>(null)
const selectedStartVerse = ref<number | null>(null)
const selectedEndVerse = ref<number | null>(null)
const correctionComment = ref('')
const { message: toastMessage, visible: toastVisible, show: showToast } = useMiniToast()

const { sending, error, sendFeedback } = useFeedback()
const { surahs, loading: surahsLoading, error: surahsError, fetchSurahOptions } = useSurahOptions()

const selectedSurah = computed(() => {
  return surahs.value.find((surah) => surah.id === selectedSurahId.value) ?? null
})

const availableVerseNumbers = computed(() => {
  const totalVerses = selectedSurah.value?.total_verses ?? 0
  return Array.from({ length: totalVerses }, (_, index) => index + 1)
})

const availableEndVerseNumbers = computed(() => {
  return availableVerseNumbers.value.filter((value) => {
    return selectedStartVerse.value === null || value >= selectedStartVerse.value
  })
})

const formError = computed(() => error.value ?? surahsError.value)

const canSubmitCorrection = computed(() => {
  return (
    !!selectedSurah.value &&
    selectedStartVerse.value !== null &&
    selectedEndVerse.value !== null &&
    selectedEndVerse.value >= selectedStartVerse.value &&
    !sending.value &&
    !surahsLoading.value
  )
})

function clampVerse(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max)
}

function syncCorrectionSelection(force = false) {
  if (!surahs.value.length) return

  const detectedVerse = props.result.verse
  const currentSurah = surahs.value.find((surah) => surah.id === selectedSurahId.value)
  const nextSurah =
    !force && currentSurah
      ? currentSurah
      : (surahs.value.find((surah) => surah.id === detectedVerse?.sourate_id) ?? surahs.value[0])

  if (!nextSurah) return

  selectedSurahId.value = nextSurah.id

  const defaultStartVerse =
    detectedVerse?.sourate_id === nextSurah.id ? detectedVerse.start_verse : 1
  const defaultEndVerse =
    detectedVerse?.sourate_id === nextSurah.id ? detectedVerse.end_verse : defaultStartVerse

  const nextStartVerse = clampVerse(
    selectedStartVerse.value ?? defaultStartVerse,
    1,
    nextSurah.total_verses,
  )
  const nextEndVerse = clampVerse(
    selectedEndVerse.value ?? defaultEndVerse,
    nextStartVerse,
    nextSurah.total_verses,
  )

  selectedStartVerse.value = nextStartVerse
  selectedEndVerse.value = nextEndVerse
}

function formatSurahOptionLabel(id: number, name: string, transliteration: string) {
  return `${id} · ${name} · ${transliteration}`
}

async function submitPositiveFeedback() {
  try {
    await sendFeedback({
      is_correct: true,
      transcription_text: props.result.transcription_text,
      detected_verse: props.result.verse,
      correction: null,
      comment: null,
    })

    feedbackSent.value = true
    showToast('Retour envoyé, merci de votre contribution !')
    emit('completed')
  } catch {
    // handled in composable
  }
}

async function openCorrectionForm() {
  showCorrectionForm.value = true

  try {
    await fetchSurahOptions()
    syncCorrectionSelection()
  } catch {
    // handled in composable
  }
}

async function submitCorrection() {
  if (!selectedSurah.value || selectedStartVerse.value === null || selectedEndVerse.value === null)
    return

  try {
    await sendFeedback({
      is_correct: false,
      transcription_text: props.result.transcription_text,
      detected_verse: props.result.verse,
      correction: {
        sourate_id: selectedSurah.value.id,
        sourate_name: selectedSurah.value.name,
        transliteration: selectedSurah.value.transliteration,
        start_verse: selectedStartVerse.value,
        end_verse: selectedEndVerse.value,
      },
      comment: correctionComment.value.trim() || null,
    })

    feedbackSent.value = true
    showToast('Retour envoyé, merci de votre contribution !')
    emit('completed')
  } catch {
    // handled in composable
  }
}

watch(selectedSurahId, (nextSurahId) => {
  const nextSurah = surahs.value.find((surah) => surah.id === nextSurahId)
  if (!nextSurah) return

  const nextStartVerse = clampVerse(selectedStartVerse.value ?? 1, 1, nextSurah.total_verses)
  selectedStartVerse.value = nextStartVerse
  selectedEndVerse.value = clampVerse(
    selectedEndVerse.value ?? nextStartVerse,
    nextStartVerse,
    nextSurah.total_verses,
  )
})

watch(selectedStartVerse, (nextStartVerse) => {
  const totalVerses = selectedSurah.value?.total_verses
  if (nextStartVerse === null || totalVerses === undefined) return

  selectedEndVerse.value = clampVerse(
    selectedEndVerse.value ?? nextStartVerse,
    nextStartVerse,
    totalVerses,
  )
})
</script>

<template>
  <div v-if="!feedbackSent" class="feedback">
      <div class="feedback-head">
        <p class="feedback-label">Validation</p>
        <p class="feedback-title">Ce résultat est-il correct&nbsp;?</p>
      </div>

      <div v-if="!showCorrectionForm" class="feedback-actions">
        <button class="feedback-action feedback-action-primary" type="button"
          aria-label="Le résultat est correct" title="Résultat correct" :disabled="sending"
          @click="submitPositiveFeedback">
          <ThumbsUp :stroke-width="2" aria-hidden="true" />
        </button>

        <button class="feedback-action feedback-action-secondary" type="button"
          aria-label="Le résultat est incorrect" title="Résultat incorrect" :disabled="sending"
          @click="openCorrectionForm">
          <ThumbsDown :stroke-width="2" aria-hidden="true" />
        </button>
      </div>

      <div v-else class="correction-panel">
        <div class="panel-head">
          <p class="panel-title">Correction</p>
          <p class="panel-subtitle">
            Renseignez le passage correct pour améliorer les prochains résultats.
          </p>
        </div>

        <div class="field">
          <label for="sourate">Sourate correcte</label>
          <select id="sourate" v-model.number="selectedSurahId" :disabled="sending || surahsLoading || !surahs.length">
            <option v-for="surah in surahs" :key="surah.id" :value="surah.id">
              {{ formatSurahOptionLabel(surah.id, surah.name, surah.transliteration) }}
            </option>
          </select>
        </div>

        <div class="field-row">
          <div class="field">
            <label for="start-verse">Verset de début</label>
            <select id="start-verse" v-model.number="selectedStartVerse"
              :disabled="sending || surahsLoading || !availableVerseNumbers.length">
              <option v-for="verseNumber in availableVerseNumbers" :key="`start-${verseNumber}`" :value="verseNumber">
                {{ verseNumber }}
              </option>
            </select>
          </div>

          <div class="field">
            <label for="end-verse">Verset de fin</label>
            <select id="end-verse" v-model.number="selectedEndVerse"
              :disabled="sending || surahsLoading || !availableVerseNumbers.length">
              <option v-for="verseNumber in availableEndVerseNumbers" :key="`end-${verseNumber}`" :value="verseNumber">
                {{ verseNumber }}
              </option>
            </select>
          </div>
        </div>

        <div class="field">
          <label for="comment">Commentaire complémentaire</label>
          <textarea id="comment" v-model="correctionComment" rows="3" placeholder="Optionnel" />
        </div>

        <div class="correction-actions">
          <button class="subtle-btn" type="button" :disabled="sending" @click="showCorrectionForm = false">
            Retour
          </button>

          <button class="submit-btn" type="button" :disabled="!canSubmitCorrection" @click="submitCorrection">
            {{ sending ? 'Envoi…' : (surahsLoading ? 'Chargement…' : 'Envoyer la correction') }}
          </button>
        </div>
      </div>

      <p v-if="formError" class="form-error">
        {{ formError }}
      </p>
  </div>

  <MiniToast :open="toastVisible" :message="toastMessage" />
</template>

<style scoped>
.feedback {
  width: 100%;
  border-radius: 28px;
  border: 1px solid rgba(230, 194, 116, 0.18);
  background:
    linear-gradient(180deg, rgba(8, 41, 36, 0.82) 0%, rgba(4, 25, 22, 0.74) 100%);
  backdrop-filter: blur(14px);
  box-shadow:
    0 20px 54px rgba(0, 12, 10, 0.24),
    inset 0 1px 0 rgba(246, 228, 184, 0.08);
  padding: 20px;
}

.feedback-head {
  display: grid;
  gap: 6px;
  justify-items: center;
  text-align: center;
}

.feedback-label {
  margin: 0;
  font-size: 12px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sawt-gold, #e6c274);
}

.feedback-title {
  margin: 0;
  font-size: 20px;
  line-height: 1.2;
  font-weight: 800;
  color: var(--sawt-ink, #f6f2e8);
}

.feedback-actions {
  margin-top: 14px;
  display: flex;
  justify-content: center;
  gap: 10px;
}

.feedback-action {
  width: 46px;
  height: 42px;
  border-radius: 14px;
  border: 1px solid rgba(230, 194, 116, 0.2);
  padding: 0;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--sawt-gold-light, #f6e4b8);
  transition:
    transform 0.2s ease,
    border-color 0.2s ease,
    background 0.2s ease,
    box-shadow 0.2s ease;
}

.feedback-action:hover {
  transform: translateY(-1px);
}

.feedback-action:disabled {
  cursor: default;
  opacity: 0.7;
}

.feedback-action:disabled:hover {
  transform: none;
}

.feedback-action-primary {
  background: rgba(15, 118, 102, 0.24);
  border-color: rgba(44, 224, 194, 0.32);
  color: var(--sawt-aqua-soft, #7ff4df);
}

.feedback-action-primary:hover {
  border-color: rgba(44, 224, 194, 0.56);
  background: rgba(15, 118, 102, 0.42);
  box-shadow: 0 10px 24px rgba(44, 224, 194, 0.16);
}

.feedback-action-secondary {
  background: rgba(14, 52, 46, 0.52);
  border-color: rgba(138, 176, 164, 0.24);
}

.feedback-action-secondary:hover {
  border-color: rgba(248, 113, 113, 0.38);
  background: rgba(127, 29, 29, 0.26);
  color: #fecaca;
  box-shadow: 0 10px 24px rgba(127, 29, 29, 0.14);
}

.feedback-action-primary:focus-visible {
  outline: 3px solid rgba(94, 240, 214, 0.34);
  outline-offset: 3px;
}

.feedback-action-secondary:focus-visible {
  outline: 3px solid rgba(230, 194, 116, 0.28);
  outline-offset: 3px;
}

.feedback-action svg {
  width: 19px;
  height: 19px;
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.correction-panel {
  margin-top: 18px;
  display: grid;
  gap: 14px;
}

.panel-head {
  display: grid;
  gap: 6px;
}

.panel-title {
  margin: 0;
  font-size: 18px;
  font-weight: 800;
  color: var(--sawt-ink, #f6f2e8);
}

.panel-subtitle {
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
  color: var(--sawt-ink-muted, #8ab0a4);
}

.field-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}

.field {
  display: grid;
  gap: 8px;
}

label {
  font-size: 13px;
  font-weight: 600;
  color: var(--sawt-ink-soft, #c4dcd4);
}

select,
textarea {
  width: 100%;
  border: 1px solid rgba(230, 194, 116, 0.2);
  border-radius: 16px;
  padding: 13px 14px;
  background: rgba(3, 24, 21, 0.85);
  color: var(--sawt-ink, #f6f2e8);
  font: inherit;
  transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
}

select:focus,
textarea:focus {
  outline: none;
  border-color: rgba(44, 224, 194, 0.48);
  box-shadow: 0 0 0 4px rgba(44, 224, 194, 0.1);
}

textarea {
  resize: vertical;
  min-height: 96px;
}

.correction-actions {
  display: flex;
  gap: 10px;
  justify-content: flex-end;
  flex-wrap: wrap;
  margin-top: 4px;
}

.subtle-btn,
.submit-btn {
  min-height: 46px;
  border-radius: 999px;
  padding: 0 18px;
  font-weight: 700;
  cursor: pointer;
  transition:
    transform 0.2s ease,
    border-color 0.2s ease,
    background 0.2s ease,
    opacity 0.2s ease;
}

.subtle-btn {
  border: 1px solid rgba(230, 194, 116, 0.2);
  background: rgba(255, 255, 255, 0.04);
  color: var(--sawt-ink-soft, #c4dcd4);
}

.subtle-btn:hover {
  transform: translateY(-1px);
  border-color: rgba(230, 194, 116, 0.42);
}

.submit-btn {
  border: 1px solid rgba(230, 194, 116, 0.48);
  background: linear-gradient(135deg, #138573 0%, #0b5a4f 100%);
  color: #fcfaf4;
  box-shadow: 0 12px 28px rgba(10, 112, 96, 0.28);
}

.submit-btn:hover:not(:disabled) {
  transform: translateY(-1px);
}

.submit-btn:disabled,
.subtle-btn:disabled {
  cursor: default;
  opacity: 0.62;
}

.submit-btn:disabled:hover,
.subtle-btn:disabled:hover {
  transform: none;
}

.form-error {
  margin: 14px 0 0;
  border-radius: 16px;
  padding: 12px 14px;
  background: rgba(127, 29, 29, 0.2);
  border: 1px solid rgba(248, 113, 113, 0.14);
  color: #fecaca;
  text-align: center;
  font-size: 14px;
  line-height: 1.55;
}

@media (max-width: 768px) {
  .feedback {
    padding: 16px;
    border-radius: 24px;
  }

  .field-row {
    grid-template-columns: 1fr;
  }

  .correction-actions {
    flex-direction: column;
  }

  .subtle-btn,
  .submit-btn {
    width: 100%;
  }
}

</style>
