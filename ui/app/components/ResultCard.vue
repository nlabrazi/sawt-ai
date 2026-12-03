<script setup lang="ts">
import { Eye } from '@lucide/vue'
import { computed, defineAsyncComponent, ref } from 'vue'

import { useApiHealth } from '~/composables/useApiHealth'
import type { RecognizeResponse } from '~/composables/useRecognition'
import { getVerseConfidenceUi } from '~/utils/verseConfidence'

const loadVerseDetailsSheet = () => import('~/components/VerseDetailsSheet.vue')
const VerseDetailsSheet = defineAsyncComponent(loadVerseDetailsSheet)

const props = defineProps<{
  result: RecognizeResponse
}>()
const { detectionPolicy } = useApiHealth()

const isDetailsOpen = ref(false)

const verseLabel = computed(() => {
  if (!props.result.verse) return ''

  const { start_verse, end_verse } = props.result.verse
  return start_verse === end_verse
    ? `Verset ${start_verse}`
    : `Versets ${start_verse} à ${end_verse}`
})

const topImam = computed(() => props.result.imam_predictions?.[0] ?? null)
const isUnconfirmed = computed(() =>
  ['ambiguous', 'probable'].includes(props.result.detection?.status ?? ''),
)
const resultKicker = computed(() => {
  return isUnconfirmed.value ? 'Proposition à vérifier' : 'Correspondance trouvée'
})
const detailsActionLabel = computed(() =>
  isUnconfirmed.value ? 'Vérifier le passage' : 'Voir le verset',
)
const showImam = computed(() => {
  return Boolean(props.result.imam_detection_enabled)
})
const confidenceUi = computed(() => {
  if (props.result.detection?.status === 'ambiguous') {
    return {
      label: 'Correspondance à confirmer',
      description: 'Le score est élevé, mais un passage voisin reste également plausible.',
      className: 'banner-warning',
    }
  }

  return getVerseConfidenceUi(
    props.result.verse?.similarity ?? 0,
    detectionPolicy.value.min_accepted_similarity,
    detectionPolicy.value.min_probable_similarity,
  )
})
const imamName = computed(() => {
  if (!topImam.value?.name) {
    switch (props.result.imam_status) {
      case 'disabled':
        return 'Détection imam désactivée'
      case 'unavailable':
        return 'Imam indisponible'
      case 'low':
        return 'Imam à confirmer'
      case 'unknown':
        return 'Imam non reconnu'
      default:
        return 'Imam indisponible'
    }
  }

  return topImam.value.name.replace(/_/g, ' ').trim()
})

const imamStatusText = computed(() => {
  if (topImam.value?.name) return ''

  switch (props.result.imam_status) {
    case 'disabled':
      return 'Identification de l’imam désactivée.'
    case 'unavailable':
      return 'Identification de l’imam temporairement indisponible.'
    case 'unknown':
      return 'Imam non reconnu pour cet extrait.'
    case 'low':
      return 'Identification de l’imam à confirmer.'
    default:
      return ''
  }
})
</script>

<template>
  <article class="result-card">
    <template v-if="result.verse">
      <section class="hero-panel">
        <p class="hero-kicker">{{ resultKicker }}</p>

        <div class="hero-main">
          <p class="surah-arabic">
            {{ result.verse.sourate_name }}
          </p>

          <p class="surah-transliteration">
            Sourate {{ result.verse.transliteration }}
          </p>

          <p class="verse-range">
            {{ verseLabel }}
          </p>
        </div>

        <div class="result-meta">
          <div class="confidence-detail" :class="confidenceUi.className">
            <span class="confidence-label">
              {{ confidenceUi.label }}
            </span>
          </div>

          <div v-if="showImam" class="imam-chip">
            {{ imamName }}
          </div>
        </div>

        <p v-if="showImam && imamStatusText" class="imam-status-text">
          {{ imamStatusText }}
        </p>

        <div class="action-row">
          <button
            class="primary-btn"
            type="button"
            @pointerenter="loadVerseDetailsSheet"
            @focus="loadVerseDetailsSheet"
            @touchstart.passive="loadVerseDetailsSheet"
            @click="isDetailsOpen = true"
          >
            <Eye class="action-icon" :stroke-width="2" aria-hidden="true" />
            {{ detailsActionLabel }}
          </button>
        </div>
      </section>

      <VerseDetailsSheet
        v-if="isDetailsOpen"
        :open="isDetailsOpen"
        :result="result"
        @close="isDetailsOpen = false"
      />
    </template>

    <template v-else>
      <section class="hero-panel empty-panel">
        <p class="hero-kicker">Aucun résultat confirmé</p>
        <h2 class="empty-title">Essayez un nouvel extrait</h2>
        <p class="empty-text">
          Le passage n’a pas pu être validé avec assez de certitude sur cette tentative.
        </p>
      </section>
    </template>
  </article>
</template>

<style scoped>
.result-card {
  display: grid;
  gap: 18px;
}

.hero-panel {
  border-radius: 24px;
  border: 1px solid rgba(230, 194, 116, 0.24);
  background: linear-gradient(170deg, rgba(8, 43, 38, 0.86), rgba(4, 26, 23, 0.82));
  box-shadow:
    inset 0 1px 0 rgba(246, 228, 184, 0.1),
    0 20px 56px rgba(0, 12, 10, 0.34);
  padding: 26px;
}

.hero-kicker {
  margin: 0;
  font-size: 13px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sawt-gold, #e6c274);
}

.hero-main {
  margin-top: 22px;
  text-align: center;
}

.surah-arabic {
  margin: 0;
  font-size: 50px;
  line-height: 1.1;
  font-family: 'Amiri', serif;
  direction: rtl;
  color: var(--sawt-gold-light, #f6e4b8);
  text-shadow: 0 0 28px rgba(230, 194, 116, 0.22);
}

.surah-transliteration {
  margin: 12px 0 0;
  font-size: 25px;
  font-weight: 800;
  text-align: center;
  color: var(--sawt-ink, #f6f2e8);
}

.verse-range {
  margin: 8px 0 0;
  color: var(--sawt-ink-soft, #c4dcd4);
  font-size: 18px;
}

.action-icon {
  width: 19px;
  height: 19px;
}

.result-meta {
  margin-top: 22px;
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 10px;
}

.confidence-detail,
.imam-chip {
  display: inline-flex;
  align-items: center;
  min-height: 38px;
  border-radius: 999px;
  border: 1px solid rgba(138, 176, 164, 0.22);
  background: rgba(255, 255, 255, 0.05);
  color: var(--sawt-ink, #f6f2e8);
}

.confidence-detail {
  padding: 0 16px;
}

.confidence-detail.banner-success {
  border-color: rgba(44, 224, 194, 0.28);
  background: rgba(44, 224, 194, 0.12);
}

.confidence-detail.banner-warning {
  border-color: rgba(230, 194, 116, 0.34);
  background: rgba(230, 194, 116, 0.12);
}

.confidence-detail.banner-error {
  border-color: rgba(239, 68, 68, 0.24);
  background: rgba(239, 68, 68, 0.12);
}

.confidence-label {
  font-size: 13px;
  font-weight: 800;
  color: var(--sawt-ink, #f6f2e8);
}

.imam-chip {
  padding: 0 16px;
  font-size: 13px;
  font-weight: 700;
  border-color: rgba(230, 194, 116, 0.24);
  color: var(--sawt-gold-light, #f6e4b8);
}

.imam-status-text {
  margin: 12px 0 0;
  text-align: center;
  color: var(--sawt-ink-muted, #8ab0a4);
  font-size: 14px;
  line-height: 1.5;
}

.action-row {
  margin-top: 24px;
  display: flex;
  justify-content: center;
  gap: 12px;
  flex-wrap: wrap;
}

.primary-btn {
  border: 1px solid rgba(230, 194, 116, 0.48);
  border-radius: 999px;
  min-height: 52px;
  padding: 0 24px;
  font-weight: 700;
  cursor: pointer;
  transition:
    transform 0.2s ease,
    opacity 0.2s ease,
    background 0.2s ease,
    border-color 0.2s ease;
}

.primary-btn:hover {
  transform: translateY(-1px);
  background: linear-gradient(135deg, #179884, #0d6b5d);
  border-color: rgba(246, 228, 184, 0.65);
}

.primary-btn:focus-visible {
  outline: 2px solid var(--sawt-focus, #5ef0d6);
  outline-offset: 3px;
}

.primary-btn {
  background: linear-gradient(135deg, #138573, #0b5a4f);
  color: #fcfaf4;
  box-shadow:
    inset 0 1px 0 rgba(246, 228, 184, 0.24),
    0 12px 32px rgba(10, 112, 96, 0.34);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
}

.empty-panel {
  text-align: center;
}

.empty-title {
  margin: 12px 0 0;
  color: var(--sawt-ink, #f6f2e8);
  font-size: 30px;
  line-height: 1.15;
}

.empty-text {
  margin: 12px auto 0;
  max-width: 560px;
  color: var(--sawt-ink-soft, #c4dcd4);
  line-height: 1.7;
}

@media (max-width: 768px) {
  .hero-panel {
    border-radius: 24px;
    padding: 18px 14px;
  }

  .hero-kicker {
    font-size: 11px;
    letter-spacing: 0.14em;
  }

  .hero-main {
    margin-top: 14px;
  }

  .surah-arabic {
    font-size: 38px;
  }

  .surah-transliteration {
    margin-top: 10px;
    font-size: 21px;
  }

  .verse-range {
    font-size: 15px;
  }

  .result-meta {
    margin-top: 16px;
    display: grid;
    gap: 8px;
  }

  .confidence-detail,
  .imam-chip {
    justify-content: center;
    min-height: 40px;
  }

  .action-row {
    margin-top: 18px;
  }

  .primary-btn {
    min-height: 48px;
    padding: 0 16px;
  }
}

@media (max-width: 360px) {
  .primary-btn {
    width: 100%;
  }
}
</style>
