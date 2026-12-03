<script setup lang="ts">
import { ArrowUpRight, BookOpen } from '@lucide/vue'
import type { HadithResult } from '~/types/hadith'

defineProps<{ hadith: HadithResult; position: number }>()
defineEmits<{ read: [hadith: HadithResult] }>()
</script>

<template>
  <article class="hadith-card">
    <div class="card-meta">
      <span class="result-number">{{ position.toString().padStart(2, '0') }}</span>
      <span class="source-label">{{ hadith.provider }}</span>
    </div>
    <h3>{{ hadith.title }}</h3>
    <p class="excerpt">{{ hadith.translation }}</p>
    <p v-if="hadith.grade" class="grade">{{ hadith.grade }}</p>
    <div class="card-actions">
      <button type="button" @click="$emit('read', hadith)">
        <BookOpen :size="17" aria-hidden="true" /> Lire le hadith
        <span class="sr-only"> : {{ hadith.title }}</span>
      </button>
      <a :href="hadith.source_url" target="_blank" rel="noopener noreferrer">
        Source <ArrowUpRight :size="16" aria-hidden="true" />
        <span class="sr-only"> HadeethEnc : {{ hadith.title }} (nouvel onglet)</span>
      </a>
    </div>
  </article>
</template>

<style scoped>
.hadith-card {
  padding: 20px;
  border: 1px solid rgba(230, 194, 116, 0.2);
  border-radius: 18px;
  background: linear-gradient(145deg, rgba(10, 48, 42, 0.9), rgba(5, 29, 26, 0.92));
  box-shadow: inset 0 1px 0 rgba(246, 228, 184, 0.06);
  transition: border-color 160ms;
}

.hadith-card:hover {
  border-color: rgba(230, 194, 116, 0.45);
}

.card-meta, .card-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.card-meta {
  color: var(--sawt-ink-muted, #8ab0a4);
  font-size: 12px;
}

.result-number {
  color: var(--sawt-gold, #e6c274);
  font-weight: 700;
}

h3 {
  margin: 12px 0 8px;
  color: var(--sawt-ink, #f6f2e8);
  font-size: 18px;
  line-height: 1.45;
  overflow-wrap: anywhere;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.excerpt {
  margin: 0;
  color: var(--sawt-ink-soft, #c4dcd4);
  line-height: 1.7;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  white-space: pre-line;
}

.grade {
  color: var(--sawt-aqua-soft, #7ff4df);
  font-size: 13px;
  line-height: 1.5;
}

.card-actions {
  margin-top: 12px;
  flex-wrap: wrap;
}

button, a {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  min-height: 44px;
  border-radius: 12px;
  font: inherit;
  font-size: 14px;
}

button {
  padding: 10px 14px;
  border: 1px solid rgba(230, 194, 116, 0.34);
  background: linear-gradient(135deg, #10695b, #0a4b41);
  color: var(--sawt-ink, #f6f2e8);
  cursor: pointer;
}

a {
  color: var(--sawt-gold-light, #f6e4b8);
  text-decoration: none;
  padding: 8px;
}

button:hover {
  background: linear-gradient(135deg, #147f6e, #0d5d51);
  border-color: rgba(246, 228, 184, 0.56);
}

button:focus-visible, a:focus-visible {
  outline: 2px solid var(--sawt-focus, #5ef0d6);
  outline-offset: 4px;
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

@media (max-width: 640px) {
  .hadith-card {
    padding: 20px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .hadith-card {
    transition: none;
  }
  .hadith-card:hover {
    transform: none;
  }
}
</style>
