// static/anim.js
/*
 * anim.js
 *
 * This script populates the `#bokeh` container with softly blurred
 * circles that gently drift across the page, creating a subtle bokeh
 * backdrop. The number, size, colour and movement of the bubbles are
 * randomized to avoid a repetitive pattern. When a user has enabled
 * reduced motion preferences, the bubbles are not generated to
 * respect accessibility concerns.
 */

(function () {
  'use strict';

  // Detect if the user prefers reduced motion; if so, we skip creating animations
  var prefersReducedMotion = false;
  try {
    prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch (e) {
    prefersReducedMotion = false;
  }

  var container = document.getElementById('bokeh');
  if (!container || prefersReducedMotion) {
    return;
  }

  // Configuration for bokeh bubbles
  var bubbleCount = 8;
  var colours = [
    'rgba(255,255,255,0.4)',
    'rgba(240,255,250,0.4)',
    'rgba(220,245,230,0.4)',
    'rgba(255,255,255,0.3)'
  ];

  function random(min, max) {
    return Math.random() * (max - min) + min;
  }

  for (var i = 0; i < bubbleCount; i++) {
    var bubble = document.createElement('div');
    bubble.className = 'bubble';

    // Randomize size between 200px and 400px for a soft bokeh effect
    var size = random(200, 400);
    bubble.style.width = size + 'px';
    bubble.style.height = size + 'px';

    // Set a radial gradient with a random colour for each bubble
    var colour = colours[Math.floor(Math.random() * colours.length)];
    bubble.style.background = 'radial-gradient(circle, ' + colour + ' 0%, rgba(255,255,255,0) 70%)';

    // Position bubbles randomly within and slightly outside the viewport
    bubble.style.top = random(-20, 100) + '%';
    bubble.style.left = random(-20, 100) + '%';

    // Randomize animation duration between 30s and 60s
    var duration = random(30, 60);
    bubble.style.animationDuration = duration + 's';

    // Randomize animation start delay up to 30s
    var delay = random(0, 30);
    bubble.style.animationDelay = delay + 's';

    container.appendChild(bubble);
  }
})();
