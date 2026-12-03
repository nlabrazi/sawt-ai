<script setup lang="ts">
import { CircleCheck } from '@lucide/vue'

defineProps<{
  open: boolean
  message: string
}>()
</script>

<template>
  <Teleport to="body">
    <Transition name="mini-toast">
      <div
        v-if="open"
        class="mini-toast"
        role="status"
        aria-live="polite"
        aria-atomic="true"
      >
        <CircleCheck class="mini-toast-icon" :stroke-width="2.25" aria-hidden="true" />
        <span>{{ message }}</span>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.mini-toast {
  position: fixed;
  left: 50%;
  bottom: calc(20px + env(safe-area-inset-bottom));
  z-index: 10000;
  max-width: calc(100vw - 24px);
  min-height: 42px;
  padding: 10px 14px;
  border: 1px solid rgba(230, 194, 116, 0.34);
  border-radius: 12px;
  background: rgba(5, 34, 30, 0.96);
  box-shadow: 0 14px 38px rgba(0, 14, 12, 0.44);
  color: #f6f2e8;
  display: inline-flex;
  align-items: center;
  gap: 9px;
  font-size: 14px;
  font-weight: 700;
  line-height: 1.3;
  text-align: left;
  pointer-events: none;
  transform: translateX(-50%);
  backdrop-filter: blur(14px);
}

.mini-toast-icon {
  width: 18px;
  height: 18px;
  flex: 0 0 auto;
  color: #4ade80;
}

.mini-toast-enter-active,
.mini-toast-leave-active {
  transition:
    opacity 160ms ease,
    transform 160ms ease;
}

.mini-toast-enter-from,
.mini-toast-leave-to {
  opacity: 0;
  transform: translate(-50%, 8px);
}

@media (min-width: 769px) {
  .mini-toast {
    bottom: calc(28px + env(safe-area-inset-bottom));
  }
}

@media (prefers-reduced-motion: reduce) {
  .mini-toast-enter-active,
  .mini-toast-leave-active {
    transition: none;
  }
}
</style>
