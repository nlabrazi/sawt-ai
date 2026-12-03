<script setup lang="ts">
import { BookOpen, CircleHelp, Mic } from '@lucide/vue'
import { Motion, MotionConfig } from 'motion-v'
import { computed, defineAsyncComponent, nextTick, onMounted, ref } from 'vue'
import { useHead, useRequestURL, useRuntimeConfig } from '#app'
import AndroidDownloadBanner from '~/components/AndroidDownloadBanner.vue'
import AppFooter from '~/components/AppFooter.vue'
import LandingScreen from '~/components/LandingScreen.vue'
import MotionScreenTransition from '~/components/MotionScreenTransition.vue'
import QuranRecognitionScreen from '~/components/QuranRecognitionScreen.vue'
import { useAndroidBackHandler } from '~/composables/useAndroidBackHandler'
import { useAndroidNavigation } from '~/composables/useAndroidNavigation'
import { useHadithSearch } from '~/composables/useHadithSearch'
import { useUiMotion } from '~/composables/useUiMotion'

const HadithSearchScreen = defineAsyncComponent(() => import('~/components/HadithSearchScreen.vue'))
const FaqScreen = defineAsyncComponent(() => import('~/components/FaqScreen.vue'))
const TafsirReviewScreen = defineAsyncComponent(() => import('~/components/TafsirReviewScreen.vue'))
const TermsOfServiceScreen = defineAsyncComponent(
  () => import('~/components/TermsOfServiceScreen.vue'),
)
const LegalNoticeScreen = defineAsyncComponent(() => import('~/components/LegalNoticeScreen.vue'))
const ContactScreen = defineAsyncComponent(() => import('~/components/ContactScreen.vue'))
const pathname = ref(useRequestURL().pathname.replace(/\/$/, '') || '/')
const internalReview = computed(() => pathname.value === '/internal/tafsir')
useHead(() =>
  internalReview.value
    ? {
        title: 'Review des tafsirs — Sawt AI',
        meta: [{ name: 'robots', content: 'noindex, nofollow' }],
      }
    : {},
)
type Screen = 'home' | 'quran' | 'hadith' | 'faq'
const mode = ref<Screen>('home')
const { canAnimate, spring } = useUiMotion()
const navigationItems = [
  { mode: 'quran', label: 'Coran', icon: Mic },
  { mode: 'hadith', label: 'Hadiths', icon: BookOpen },
  { mode: 'faq', label: 'FAQ', icon: CircleHelp },
] as const
const activeIndex = computed(() => navigationItems.findIndex((item) => item.mode === mode.value))
// Server-rendered navigation becomes interactive once Vue has hydrated it.
const ready = ref(false)
onMounted(() => {
  ready.value = true
})
const hadithSearch = useHadithSearch()
const navigationLocked = ref(false)
const content = ref<HTMLElement | null>(null)
useAndroidNavigation({
  siteUrl: String(useRuntimeConfig().public.siteUrl || 'https://sawt-ai.nabster.dev'),
  getPath: () => pathname.value,
  setPath: (path) => {
    pathname.value = path
  },
})
useAndroidBackHandler(async () => {
  if (navigationLocked.value) return true
  if (pathname.value !== '/' || mode.value === 'home') return false
  await returnHome()
  return true
})

async function selectMode(nextMode: Screen) {
  if (navigationLocked.value || mode.value === nextMode) return
  if (mode.value === 'hadith') hadithSearch.reset()
  mode.value = nextMode
  await nextTick()
  content.value?.focus({ preventScroll: true })
}

async function returnHome() {
  if (navigationLocked.value) return
  hadithSearch.reset()
  await selectMode('home')
}
</script>

<template>
  <TafsirReviewScreen v-if="internalReview" />
  <TermsOfServiceScreen v-else-if="pathname === '/terms-of-service'" />
  <LegalNoticeScreen v-else-if="pathname === '/legal-notice'" />
  <ContactScreen v-else-if="pathname === '/contact'" />
  <MotionConfig v-else reduced-motion="user">
    <main class="page">
      <div class="page-content">
        <AndroidDownloadBanner />
        <header class="app-header">
          <button
            class="brand"
            type="button"
            aria-label="Sawt AI — Accueil et réinitialisation"
            :disabled="!ready || navigationLocked"
            :aria-describedby="navigationLocked ? 'mode-lock-hint' : undefined"
            @click="returnHome"
          >
            <span>Sawt</span><span class="brand-mark">AI</span>
          </button>
          <nav aria-label="Navigation principale" class="mode-selector">
            <Motion
              as="span"
              v-if="activeIndex >= 0"
              class="mode-highlight"
              aria-hidden="true"
              :initial="false"
              :animate="{ x: `${activeIndex * 100}%`, opacity: 1 }"
              :transition="spring"
            />
            <Motion
              as="button"
              v-for="item in navigationItems"
              :key="item.mode"
              type="button"
              :aria-pressed="mode === item.mode"
              :disabled="!ready || (navigationLocked && mode !== item.mode)"
              :aria-describedby="navigationLocked && mode !== item.mode ? 'mode-lock-hint' : undefined"
              :while-press="canAnimate && !navigationLocked ? { scale: 0.94 } : undefined"
              :transition="spring"
              @click="selectMode(item.mode)"
            >
              <component :is="item.icon" :size="17" aria-hidden="true" /> {{ item.label }}
            </Motion>
          </nav>
          <p v-if="navigationLocked" id="mode-lock-hint" class="sr-only" role="status">
            Terminez l’enregistrement pour changer d’écran.
          </p>
        </header>
        <div ref="content" class="experience" tabindex="-1">
          <MotionScreenTransition>
            <LandingScreen v-if="mode === 'home'" key="home" :disabled="!ready" @navigate="selectMode" />
            <QuranRecognitionScreen
              v-else-if="mode === 'quran'"
              key="quran"
              @navigation-lock="navigationLocked = $event"
            />
            <HadithSearchScreen v-else-if="mode === 'hadith'" key="hadith" :search-state="hadithSearch" />
            <FaqScreen v-else key="faq" />
          </MotionScreenTransition>
        </div>
        <AppFooter />
      </div>
    </main>
  </MotionConfig>
</template>

<style scoped>
:global(:root) {
  --sawt-bg-top: #042520;
  --sawt-bg-mid: #031c19;
  --sawt-bg-bottom: #021412;
  --sawt-surface: #072924;
  --sawt-surface-elevated: #0b352f;
  --sawt-surface-hover: #10423b;
  --sawt-border: rgba(230, 194, 116, 0.2);
  --sawt-border-subtle: rgba(132, 189, 175, 0.18);
  --sawt-border-strong: rgba(230, 194, 116, 0.44);
  --sawt-gold: #e6c274;
  --sawt-gold-light: #f6e4b8;
  --sawt-gold-deep: #b89146;
  --sawt-aqua: #2ce0c2;
  --sawt-aqua-soft: #7ff4df;
  --sawt-emerald: #0f7666;
  --sawt-emerald-strong: #0c5f53;
  --sawt-ink: #f6f2e8;
  --sawt-ink-soft: #c4dcd4;
  --sawt-ink-muted: #8ab0a4;
  --sawt-focus: #5ef0d6;
}

:global(html, body, #__nuxt) {
  min-height: 100%;
}

:global(body) {
  margin: 0;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: var(--sawt-bg-mid);
  color: var(--sawt-ink);
}

:global(html) {
  color-scheme: dark;
}

:global(button, summary, a) {
  touch-action: manipulation;
}

:global(.sr-only) {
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

:global(*) {
  box-sizing: border-box;
}

.page {
  position: relative;
  min-height: 100vh;
  min-height: 100dvh;
  overflow-x: clip;
  color: var(--sawt-ink);
  background:
    radial-gradient(ellipse 85% 45% at 50% 0%, rgba(16, 114, 98, 0.26), transparent 68%),
    linear-gradient(180deg, var(--sawt-bg-top) 0%, var(--sawt-bg-mid) 54%, var(--sawt-bg-bottom) 100%);
  isolation: isolate;
}

.page::before {
  content: '';
  position: absolute;
  z-index: -1;
  top: -240px;
  left: 50%;
  width: min(860px, 125vw);
  height: 600px;
  border-radius: 999px;
  background: radial-gradient(circle at 50% 42%, rgba(44, 224, 194, 0.16), rgba(230, 194, 116, 0.07) 48%, transparent 74%);
  filter: blur(110px);
  transform: translateX(-50%);
  pointer-events: none;
}

.page::after {
  content: '';
  position: absolute;
  z-index: -1;
  inset: 0;
  pointer-events: none;
  background-image:
    radial-gradient(rgba(230, 194, 116, 0.24) 0.75px, transparent 0.75px),
    radial-gradient(rgba(94, 240, 214, 0.16) 0.75px, transparent 0.75px);
  background-size: 32px 32px;
  background-position: 0 0, 16px 16px;
  mask-image: linear-gradient(rgba(0, 0, 0, 0.85), #000 28%, transparent 82%);
  opacity: 0.28;
}

.page-content {
  min-height: 100vh;
  min-height: 100dvh;
  display: flex;
  flex-direction: column;
}

.app-header {
  position: relative;
  z-index: 1;
  width: min(100%, 980px);
  margin: 0 auto;
  padding: calc(20px + env(safe-area-inset-top, 0px)) max(20px, env(safe-area-inset-right, 0px)) 0 max(20px, env(safe-area-inset-left, 0px));
  display: grid;
  justify-items: center;
  gap: 12px;
}

.brand {
  display: flex;
  align-items: baseline;
  justify-content: center;
  gap: 5px;
  min-height: 44px;
  padding: 8px 16px;
  border: 0;
  border-radius: 12px;
  background: transparent;
  color: var(--sawt-ink);
  font-family: Amiri, Georgia, serif;
  font-size: 29px;
  cursor: pointer;
  line-height: 1;
  font-weight: 700;
  letter-spacing: 0.01em;
}

.brand-mark {
  color: var(--sawt-gold);
  background: linear-gradient(135deg, var(--sawt-gold-light), var(--sawt-gold) 58%, var(--sawt-gold-deep));
  background-clip: text;
  -webkit-text-fill-color: transparent;
  font-size: 18px;
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  font-weight: 800;
  letter-spacing: 0.06em;
}

.mode-selector {
  position: relative;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  width: min(100%, 336px);
  isolation: isolate;
  padding: 3px;
  gap: 0;
  border: 1px solid rgba(230, 194, 116, 0.24);
  border-radius: 999px;
  background: rgba(6, 37, 33, 0.84);
  box-shadow:
    inset 0 1px 0 rgba(246, 228, 184, 0.08),
    0 10px 30px rgba(0, 12, 10, 0.32);
}

.mode-highlight {
  box-sizing: border-box;
  position: absolute;
  z-index: -1;
  top: 3px;
  bottom: 3px;
  left: 3px;
  width: calc((100% - 6px) / 3);
  border: 1px solid rgba(230, 194, 116, 0.42);
  border-radius: 999px;
  background: linear-gradient(135deg, #105e52, #0b443c);
  pointer-events: none;
  box-shadow:
    inset 0 1px 0 rgba(246, 228, 184, 0.2),
    0 2px 14px rgba(44, 224, 194, 0.16);
}

.mode-selector button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 44px;
  min-width: 0;
  padding: 10px 12px;
  border: 1px solid transparent;
  border-radius: 999px;
  background: transparent;
  color: var(--sawt-ink-muted);
  font: inherit;
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: background 160ms, color 160ms;
}

.mode-selector button:hover:not(:disabled) {
  color: var(--sawt-ink);
}

.mode-selector button[aria-pressed='true'] {
  color: var(--sawt-gold-light);
}

.mode-selector button svg {
  flex-shrink: 0;
}

.mode-selector button:disabled,
.brand:disabled {
  opacity: .5;
  cursor: default;
}

.mode-selector button:focus-visible,
.brand:focus-visible {
  outline: 2px solid var(--sawt-focus);
  outline-offset: 3px;
}

.experience {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  padding-left: env(safe-area-inset-left, 0px);
  padding-right: env(safe-area-inset-right, 0px);
}

.experience:focus {
  outline: none;
}

@media (max-width: 640px) {
  .app-header {
    padding-inline: max(16px, env(safe-area-inset-left, 0px)) max(16px, env(safe-area-inset-right, 0px));
    gap: 12px;
  }

  .mode-selector button {
    padding-inline: 8px;
    gap: 6px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .mode-selector button,
  .mode-highlight {
    transition: none;
  }
}
</style>
