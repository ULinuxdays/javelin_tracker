const DEFAULT_DELAY_MS = 0;
const DEFAULT_DURATION_MS = 650;
const DEFAULT_OFFSET = 0.15;
const DEFAULT_STAGGER_MS = 120;

const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
const observed = new WeakSet();
const observersByOffset = new Map();

function numberValue(raw, fallback) {
  if (raw == null || raw === '') {
    return fallback;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function offsetValue(raw) {
  return clamp(numberValue(raw, DEFAULT_OFFSET), 0, 1);
}

function isOnce(element) {
  return element.dataset.animateOnce === 'true';
}

function reveal(element) {
  element.classList.add('is-visible');
}

function conceal(element) {
  element.classList.remove('is-visible');
}

function setTimingVariables(element) {
  const delay = Math.max(0, numberValue(element.dataset.animateDelay, DEFAULT_DELAY_MS));
  const duration = Math.max(1, numberValue(element.dataset.animateDuration, DEFAULT_DURATION_MS));
  element.style.setProperty('--animate-delay', `${delay}ms`);
  element.style.setProperty('--animate-duration', `${duration}ms`);
}

function inView(element, offset) {
  const rect = element.getBoundingClientRect();
  const viewportHeight = window.innerHeight || document.documentElement.clientHeight;
  const triggerLine = viewportHeight * (1 - offset);
  return rect.top <= triggerLine && rect.bottom >= 0;
}

function createObserver(offset) {
  const key = offset.toFixed(3);
  if (observersByOffset.has(key)) {
    return observersByOffset.get(key);
  }

  const observer = new IntersectionObserver(
    (entries, currentObserver) => {
      entries.forEach((entry) => {
        const element = entry.target;
        if (entry.isIntersecting) {
          reveal(element);
          if (isOnce(element)) {
            currentObserver.unobserve(element);
          }
          return;
        }

        if (!isOnce(element)) {
          conceal(element);
        }
      });
    },
    { threshold: offset }
  );

  observersByOffset.set(key, observer);
  return observer;
}

function withRootMatch(root, selector) {
  const rootElement = root instanceof Element ? root : null;
  const matches = rootElement && rootElement.matches(selector) ? [rootElement] : [];
  return [...matches, ...root.querySelectorAll(selector)];
}

function applyGroupStagger(root) {
  const groups = withRootMatch(root, '[data-animate-group]');
  groups.forEach((group) => {
    const baseDelay = Math.max(0, numberValue(group.dataset.animateDelay, DEFAULT_DELAY_MS));
    const stagger = Math.max(0, numberValue(group.dataset.animateStagger, DEFAULT_STAGGER_MS));

    Array.from(group.children).forEach((child, index) => {
      if (!(child instanceof HTMLElement)) {
        return;
      }

      if (!child.dataset.animate) {
        child.dataset.animate = 'in';
      }
      if (!child.hasAttribute('data-animate-delay')) {
        child.dataset.animateDelay = String(baseDelay + index * stagger);
      }
      if (!child.hasAttribute('data-animate-duration') && group.dataset.animateDuration) {
        child.dataset.animateDuration = group.dataset.animateDuration;
      }
      if (!child.hasAttribute('data-animate-offset') && group.dataset.animateOffset) {
        child.dataset.animateOffset = group.dataset.animateOffset;
      }
      if (!child.hasAttribute('data-animate-once') && group.dataset.animateOnce) {
        child.dataset.animateOnce = group.dataset.animateOnce;
      }
    });
  });
}

export function initAnimations(root = document) {
  if (!root || typeof root.querySelectorAll !== 'function') {
    return;
  }

  document.documentElement.classList.add('has-animate-js');
  applyGroupStagger(root);

  const targets = withRootMatch(root, '[data-animate="in"]');
  if (!targets.length) {
    return;
  }

  targets.forEach(setTimingVariables);

  if (reducedMotionQuery.matches || !('IntersectionObserver' in window)) {
    targets.forEach(reveal);
    return;
  }

  targets.forEach((element) => {
    const offset = offsetValue(element.dataset.animateOffset);
    const once = isOnce(element);

    if (inView(element, offset)) {
      reveal(element);
      if (once) {
        return;
      }
    } else if (!once) {
      conceal(element);
    }

    if (observed.has(element)) {
      return;
    }

    const observer = createObserver(offset);
    observer.observe(element);
    observed.add(element);
  });
}

function boot() {
  initAnimations(document);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot, { once: true });
} else {
  boot();
}

window.ThrowAnimations = {
  init: initAnimations,
};
