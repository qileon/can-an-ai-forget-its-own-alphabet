(function () {
  "use strict";

  const DATA = typeof window !== "undefined" ? window.ALPHABET_DATA : null;
  const READ_COLOR = "#338ced";
  const VARIETY_COLOR = "#f47230";
  const TILE_COLS = 3;
  const TILE_ROWS = 2;
  const TILE_SAMPLES = TILE_COLS * TILE_ROWS;

  let CHART_W = 860;
  const CHART_H = 175;
  const CHART_PAD_L = 42;
  const CHART_PAD_R = 110;
  const CHART_PAD_T = 16;
  const CHART_PAD_B = 26;

  function shareKey(share) {
    const pct = Math.round(share * 1e12) / 1e10;
    return "r" + String(pct);
  }

  function formatShare(share) {
    const pct = Math.round(share * 1e12) / 1e10;
    return String(pct) + "%";
  }

  function familyLabel(family) {
    if (family === "flow") return "Flow";
    if (family === "vae") return "VAE";
    return family.charAt(0).toUpperCase() + family.slice(1);
  }

  function cleanWord(raw) {
    return String(raw || "")
      .toUpperCase()
      .replace(/[^A-Z]/g, "")
      .slice(0, 12);
  }

  function shuffledVariantOrder(numVariants, stepSeed) {
    const arr = [];
    for (let i = 0; i < numVariants; i += 1) {
      arr.push(i);
    }
    if (numVariants <= 1 || stepSeed === 0) return arr;
    let x = (stepSeed * 2654435761 + 1013904223) >>> 0;
    for (let i = arr.length - 1; i > 0; i -= 1) {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
      const j = x % (i + 1);
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  function init() {
    const missingEl = document.getElementById("missing-data");
    const appEl = document.getElementById("app");
    if (!DATA || !DATA.conditions || Object.keys(DATA.conditions).length === 0) {
      if (missingEl) missingEl.hidden = false;
      return;
    }
    if (appEl) appEl.hidden = false;

    const letters = DATA.letters;
    const tileSize = DATA.tileSize || 28;
    const numVariants = DATA.variants || 4;
    const families = (DATA.families && DATA.families.length > 0)
      ? DATA.families
      : Array.from(new Set(Object.values(DATA.conditions).map(function (c) { return c.family; })));
    const shares = (DATA.shares && DATA.shares.length > 0)
      ? DATA.shares
      : Array.from(new Set(Object.values(DATA.conditions).map(function (c) { return c.share; }))).sort(function (a, b) { return a - b; });

    const state = {
      family: families[0],
      share: shares[0],
      genIndex: 0,
      seedIndex: 0,
      shuffleCount: 0,
      hoverIndex: null,
      playing: false,
      timerId: null,
      word: cleanWord(document.getElementById("word-input").value || "BANANA"),
    };

    const spriteCache = new Map();
    const reducedMotionQuery = window.matchMedia
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : { matches: false };

    const wordInput = document.getElementById("word-input");
    const wordOutput = document.getElementById("word-output");
    const playBtn = document.getElementById("play-btn");
    const genSlider = document.getElementById("gen-slider");
    const genValue = document.getElementById("gen-value");
    const meanReadValue = document.getElementById("mean-read-value");
    const seedInfo = document.getElementById("seed-info");
    const shareButtonsEl = document.getElementById("share-buttons");
    const familyButtonsEl = document.getElementById("family-buttons");
    const shuffleBtn = document.getElementById("shuffle-btn");
    const trendChart = document.getElementById("trend-chart");
    const chartTooltip = document.getElementById("chart-tooltip");
    const letterGrid = document.getElementById("letter-grid");

    function currentCondition() {
      const key = state.family + "_" + shareKey(state.share);
      if (DATA.conditions[key]) return DATA.conditions[key];
      const byFamily = Object.values(DATA.conditions).find(function (c) {
        return c.family === state.family;
      });
      if (byFamily) {
        state.share = byFamily.share;
        return byFamily;
      }
      return Object.values(DATA.conditions)[0];
    }

    function currentSpriteUrl(cond) {
      if (cond.sprites && cond.sprites.length > 0) {
        return cond.sprites[state.seedIndex % cond.sprites.length];
      }
      return cond.sprite;
    }

    function loadSprite(url, onLoad) {
      const cached = spriteCache.get(url);
      if (cached) {
        if (cached.complete && cached.naturalWidth > 0) {
          onLoad(cached);
        } else {
          cached.addEventListener("load", function () { onLoad(cached); }, { once: true });
        }
        return;
      }
      const img = new Image();
      img.decoding = "async";
      img.addEventListener("load", function () { onLoad(img); }, { once: true });
      img.src = url;
      spriteCache.set(url, img);
    }

    function drawSingleGlyph(canvas, img, genIndex, letterIndex, variantIndex) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const sx = (letterIndex * numVariants + (variantIndex % numVariants)) * tileSize;
      const sy = genIndex * tileSize;
      ctx.drawImage(img, sx, sy, tileSize, tileSize, 0, 0, canvas.width, canvas.height);
    }

    function drawTileSheet(canvas, img, genIndex, letterIndex, variantOrder) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const gap = 2;
      const cellW = (canvas.width - gap * (TILE_COLS - 1)) / TILE_COLS;
      const cellH = (canvas.height - gap * (TILE_ROWS - 1)) / TILE_ROWS;
      const sy = genIndex * tileSize;
      for (let i = 0; i < TILE_SAMPLES; i += 1) {
        const col = i % TILE_COLS;
        const row = Math.floor(i / TILE_COLS);
        const variantIdx = variantOrder[i % variantOrder.length];
        const sx = (letterIndex * numVariants + (variantIdx % numVariants)) * tileSize;
        const dx = Math.round(col * (cellW + gap));
        const dy = Math.round(row * (cellH + gap));
        ctx.drawImage(img, sx, sy, tileSize, tileSize, dx, dy, Math.round(cellW), Math.round(cellH));
      }
    }

    // Build segmented buttons
    const shareButtons = [];
    shares.forEach(function (sh) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn";
      btn.textContent = formatShare(sh);
      btn.setAttribute("aria-pressed", String(sh === state.share));
      btn.addEventListener("click", function () {
        state.share = sh;
        syncCondition();
      });
      shareButtonsEl.appendChild(btn);
      shareButtons.push({ share: sh, btn: btn });
    });

    const familyButtons = [];
    families.forEach(function (fam) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn";
      btn.textContent = familyLabel(fam);
      btn.setAttribute("aria-pressed", String(fam === state.family));
      btn.addEventListener("click", function () {
        state.family = fam;
        syncCondition();
      });
      familyButtonsEl.appendChild(btn);
      familyButtons.push({ family: fam, btn: btn });
    });

    // Build 26 letter tiles once
    const tiles = letters.map(function (ch) {
      const tile = document.createElement("div");
      tile.className = "tile";

      const head = document.createElement("div");
      head.className = "tile-head";

      const nameEl = document.createElement("span");
      nameEl.className = "tile-letter";
      nameEl.textContent = ch;
      head.appendChild(nameEl);

      const canvas = document.createElement("canvas");
      canvas.className = "tile-canvas";
      canvas.width = 112;
      canvas.height = 74;
      canvas.setAttribute("aria-label", "Six generated drawings of letter " + ch);

      const metrics = document.createElement("div");
      metrics.className = "tile-metrics";

      const readMetric = document.createElement("div");
      readMetric.className = "tile-metric";
      const readRow = document.createElement("div");
      readRow.className = "tile-metric-row";
      const readLabel = document.createElement("span");
      readLabel.className = "tile-metric-label";
      readLabel.textContent = "Read";
      const readVal = document.createElement("span");
      readVal.className = "tile-metric-val";
      readVal.textContent = "0%";
      readRow.appendChild(readLabel);
      readRow.appendChild(readVal);
      const readBar = document.createElement("div");
      readBar.className = "tile-bar";
      const readFill = document.createElement("div");
      readFill.className = "tile-bar-fill tile-bar-read";
      readBar.appendChild(readFill);
      readMetric.appendChild(readRow);
      readMetric.appendChild(readBar);

      const varMetric = document.createElement("div");
      varMetric.className = "tile-metric";
      const varRow = document.createElement("div");
      varRow.className = "tile-metric-row";
      const varLabel = document.createElement("span");
      varLabel.className = "tile-metric-label";
      varLabel.textContent = "Variety";
      const varVal = document.createElement("span");
      varVal.className = "tile-metric-val";
      varVal.textContent = "0%";
      varRow.appendChild(varLabel);
      varRow.appendChild(varVal);
      const varBar = document.createElement("div");
      varBar.className = "tile-bar";
      const varFill = document.createElement("div");
      varFill.className = "tile-bar-fill tile-bar-variety";
      varBar.appendChild(varFill);
      varMetric.appendChild(varRow);
      varMetric.appendChild(varBar);

      metrics.appendChild(readMetric);
      metrics.appendChild(varMetric);

      tile.appendChild(head);
      tile.appendChild(canvas);
      tile.appendChild(metrics);
      letterGrid.appendChild(tile);

      return {
        canvas: canvas,
        readVal: readVal,
        readFill: readFill,
        varVal: varVal,
        varFill: varFill,
        varMetric: varMetric,
      };
    });

    function renderWord(img) {
      wordOutput.innerHTML = "";
      if (!state.word) {
        const empty = document.createElement("span");
        empty.className = "word-empty";
        empty.textContent = "Type letters A to Z above.";
        wordOutput.appendChild(empty);
        return;
      }
      const variantOrder = shuffledVariantOrder(numVariants, state.shuffleCount);
      const seenCount = new Array(26).fill(0);
      for (let i = 0; i < state.word.length; i += 1) {
        const code = state.word.charCodeAt(i) - 65;
        if (code < 0 || code >= 26) continue;
        const occ = seenCount[code];
        seenCount[code] += 1;
        const variantIdx = variantOrder[occ % variantOrder.length];
        const canvas = document.createElement("canvas");
        canvas.className = "word-glyph";
        canvas.width = 60;
        canvas.height = 60;
        canvas.setAttribute("aria-label", state.word[i]);
        if (img) {
          drawSingleGlyph(canvas, img, state.genIndex, code, variantIdx);
        }
        wordOutput.appendChild(canvas);
      }
    }

    function chartMetrics(cond) {
      const plotW = CHART_W - CHART_PAD_L - CHART_PAD_R;
      const plotH = CHART_H - CHART_PAD_T - CHART_PAD_B;
      const meansRead = cond.meanRead || [];
      const meansSpread = cond.meanSpread || [];
      let maxVal = 1.0;
      for (let i = 0; i < meansRead.length; i += 1) {
        if (meansRead[i] > maxVal) maxVal = meansRead[i];
      }
      for (let i = 0; i < meansSpread.length; i += 1) {
        if (meansSpread[i] > maxVal) maxVal = meansSpread[i];
      }
      const yMax = maxVal > 1.0 ? Math.ceil(maxVal * 10) / 10 : 1.0;
      return { plotW: plotW, plotH: plotH, yMax: yMax };
    }

    function renderChart(cond) {
      // One chart unit is one screen pixel, so the labels stay readable on phones.
      CHART_W = Math.max(280, Math.round(trendChart.clientWidth) || CHART_W);
      trendChart.setAttribute("viewBox", "0 0 " + CHART_W + " " + CHART_H);
      const gens = cond.generations;
      const meansRead = cond.meanRead || [];
      const meansSpread = cond.meanSpread || null;
      const n = gens.length;
      const m = chartMetrics(cond);

      const xFor = function (idx) {
        if (n <= 1) return CHART_PAD_L;
        return CHART_PAD_L + (idx / (n - 1)) * m.plotW;
      };
      const yFor = function (val) {
        const clamped = Math.max(0, Math.min(m.yMax, val));
        return CHART_PAD_T + (1 - clamped / m.yMax) * m.plotH;
      };

      const readPoints = meansRead.map(function (v, idx) {
        return xFor(idx).toFixed(1) + "," + yFor(v).toFixed(1);
      }).join(" ");

      let spreadLineSvg = "";
      let spreadCurSvg = "";
      let spreadHoverSvg = "";
      let labelsSvg = "";

      const lastIdx = n - 1;
      const endX = xFor(lastIdx) + 8;
      let readLabelY = yFor(meansRead[lastIdx]) + 4;
      let spreadLabelY = null;

      if (meansSpread && meansSpread.length === n) {
        const spreadPoints = meansSpread.map(function (v, idx) {
          return xFor(idx).toFixed(1) + "," + yFor(v).toFixed(1);
        }).join(" ");
        spreadLineSvg =
          '<polyline fill="none" stroke="' + VARIETY_COLOR + '" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" points="' + spreadPoints + '" />';

        const curSX = xFor(state.genIndex);
        const curSY = yFor(meansSpread[state.genIndex]);
        spreadCurSvg =
          '<circle cx="' + curSX.toFixed(1) + '" cy="' + curSY.toFixed(1) + '" r="4.8" fill="' + VARIETY_COLOR + '" stroke="var(--bg-card)" stroke-width="2" />';

        spreadLabelY = yFor(meansSpread[lastIdx]) + 4;
        if (Math.abs(readLabelY - spreadLabelY) < 16) {
          const mid = (readLabelY + spreadLabelY) / 2;
          if (readLabelY <= spreadLabelY) {
            readLabelY = mid - 8;
            spreadLabelY = mid + 8;
          } else {
            spreadLabelY = mid - 8;
            readLabelY = mid + 8;
          }
        }
        readLabelY = Math.max(CHART_PAD_T + 8, Math.min(CHART_H - CHART_PAD_B, readLabelY));
        spreadLabelY = Math.max(CHART_PAD_T + 8, Math.min(CHART_H - CHART_PAD_B, spreadLabelY));

        labelsSvg =
          '<text x="' + endX.toFixed(1) + '" y="' + readLabelY.toFixed(1) + '" font-size="12" font-weight="600" fill="' + READ_COLOR + '">Read ' + Math.round(meansRead[lastIdx] * 100) + '%</text>' +
          '<text x="' + endX.toFixed(1) + '" y="' + spreadLabelY.toFixed(1) + '" font-size="12" font-weight="600" fill="' + VARIETY_COLOR + '">Variety ' + Math.round(meansSpread[lastIdx] * 100) + '%</text>';
      } else {
        labelsSvg =
          '<text x="' + endX.toFixed(1) + '" y="' + readLabelY.toFixed(1) + '" font-size="12" font-weight="600" fill="' + READ_COLOR + '">Read ' + Math.round(meansRead[lastIdx] * 100) + '%</text>';
      }

      const ticks = [0, 0.5, 1.0];
      let gridSvg = "";
      ticks.forEach(function (val) {
        const yy = yFor(val).toFixed(1);
        gridSvg +=
          '<line x1="' + CHART_PAD_L + '" y1="' + yy + '" x2="' + (CHART_W - CHART_PAD_R) + '" y2="' + yy + '" stroke="var(--hairline)" stroke-width="1" />' +
          '<text x="' + (CHART_PAD_L - 8) + '" y="' + (Number(yy) + 4) + '" text-anchor="end" font-size="11" fill="var(--text-secondary)">' + Math.round(val * 100) + '%</text>';
      });

      const curX = xFor(state.genIndex);
      const curRY = yFor(meansRead[state.genIndex]);

      let hoverSvg = "";
      if (state.hoverIndex !== null && state.hoverIndex >= 0 && state.hoverIndex < n) {
        const hx = xFor(state.hoverIndex);
        const hRY = yFor(meansRead[state.hoverIndex]);
        hoverSvg =
          '<line x1="' + hx.toFixed(1) + '" y1="' + CHART_PAD_T + '" x2="' + hx.toFixed(1) + '" y2="' + (CHART_H - CHART_PAD_B) + '" stroke="var(--text-secondary)" stroke-width="1" stroke-dasharray="3 3" opacity="0.7" />' +
          '<circle cx="' + hx.toFixed(1) + '" cy="' + hRY.toFixed(1) + '" r="4" fill="var(--bg-card)" stroke="' + READ_COLOR + '" stroke-width="2" />';
        if (meansSpread && meansSpread.length === n) {
          const hSY = yFor(meansSpread[state.hoverIndex]);
          spreadHoverSvg =
            '<circle cx="' + hx.toFixed(1) + '" cy="' + hSY.toFixed(1) + '" r="4" fill="var(--bg-card)" stroke="' + VARIETY_COLOR + '" stroke-width="2" />';
        }
      }

      const svg =
        gridSvg +
        '<text x="' + CHART_PAD_L + '" y="' + (CHART_H - 6) + '" text-anchor="start" font-size="11" fill="var(--text-secondary)">Gen ' + gens[0] + '</text>' +
        '<text x="' + (CHART_W - CHART_PAD_R) + '" y="' + (CHART_H - 6) + '" text-anchor="end" font-size="11" fill="var(--text-secondary)">Gen ' + gens[lastIdx] + '</text>' +
        '<line x1="' + curX.toFixed(1) + '" y1="' + CHART_PAD_T + '" x2="' + curX.toFixed(1) + '" y2="' + (CHART_H - CHART_PAD_B) + '" stroke="var(--hairline)" stroke-width="1.4" />' +
        hoverSvg +
        spreadHoverSvg +
        '<polyline fill="none" stroke="' + READ_COLOR + '" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" points="' + readPoints + '" />' +
        spreadLineSvg +
        '<circle cx="' + curX.toFixed(1) + '" cy="' + curRY.toFixed(1) + '" r="4.8" fill="' + READ_COLOR + '" stroke="var(--bg-card)" stroke-width="2" />' +
        spreadCurSvg +
        labelsSvg;

      trendChart.innerHTML = svg;
    }

    function updateTooltip(cond) {
      if (state.hoverIndex === null || state.hoverIndex < 0 || state.hoverIndex >= cond.generations.length) {
        chartTooltip.hidden = true;
        return;
      }
      const idx = state.hoverIndex;
      const genNum = cond.generations[idx];
      const readPct = Math.round(cond.meanRead[idx] * 100);
      let html = "Gen " + genNum + ' · <span class="tt-read">Read ' + readPct + "%</span>";
      if (cond.meanSpread && cond.meanSpread.length > idx) {
        const varPct = Math.round(cond.meanSpread[idx] * 100);
        html += ' · <span class="tt-variety">Variety ' + varPct + "%</span>";
      }
      chartTooltip.innerHTML = html;
      chartTooltip.hidden = false;

      const stageRect = trendChart.getBoundingClientRect();
      const n = cond.generations.length;
      const m = chartMetrics(cond);
      const svgX = n <= 1 ? CHART_PAD_L : CHART_PAD_L + (idx / (n - 1)) * m.plotW;
      const pxX = (svgX / CHART_W) * stageRect.width;
      const ttW = chartTooltip.offsetWidth;
      const clampedLeft = Math.max(0, Math.min(stageRect.width - ttW, pxX - ttW / 2));
      chartTooltip.style.left = clampedLeft.toFixed(0) + "px";
    }

    function indexFromPointer(ev, cond) {
      const n = cond.generations.length;
      if (n <= 1) return 0;
      const rect = trendChart.getBoundingClientRect();
      const relX = (ev.clientX - rect.left) / rect.width;
      const plotW = CHART_W - CHART_PAD_L - CHART_PAD_R;
      const norm = (relX * CHART_W - CHART_PAD_L) / plotW;
      const clamped = Math.max(0, Math.min(1, norm));
      return Math.round(clamped * (n - 1));
    }

    function render() {
      const cond = currentCondition();
      const gens = cond.generations;
      if (state.genIndex >= gens.length) {
        state.genIndex = gens.length - 1;
      }
      genSlider.max = String(gens.length - 1);
      genSlider.value = String(state.genIndex);

      const genNum = gens[state.genIndex];
      const meanReadPct = Math.round(cond.meanRead[state.genIndex] * 100);
      genValue.textContent = String(genNum);
      if (cond.meanSpread && cond.meanSpread.length > state.genIndex) {
        const meanVarPct = Math.round(cond.meanSpread[state.genIndex] * 100);
        meanReadValue.textContent = "Read " + meanReadPct + "% \u00b7 Variety " + meanVarPct + "%";
      } else {
        meanReadValue.textContent = "Read " + meanReadPct + "%";
      }
      seedInfo.textContent = cond.seeds + (cond.seeds === 1 ? " seed" : " seeds");

      shareButtons.forEach(function (item) {
        const exists = Boolean(DATA.conditions[state.family + "_" + shareKey(item.share)]);
        item.btn.disabled = !exists;
        item.btn.setAttribute("aria-pressed", String(item.share === state.share));
      });
      familyButtons.forEach(function (item) {
        item.btn.setAttribute("aria-pressed", String(item.family === state.family));
      });

      const readRow = cond.read[state.genIndex];
      const spreadRow = cond.spread ? cond.spread[state.genIndex] : null;
      for (let c = 0; c < 26; c += 1) {
        const rPct = Math.round(readRow[c] * 100);
        tiles[c].readVal.textContent = rPct + "%";
        tiles[c].readFill.style.width = Math.max(0, Math.min(100, rPct)) + "%";
        if (spreadRow) {
          const vPct = Math.round(spreadRow[c] * 100);
          tiles[c].varMetric.hidden = false;
          tiles[c].varVal.textContent = vPct + "%";
          tiles[c].varFill.style.width = Math.max(0, Math.min(100, vPct)) + "%";
        } else {
          tiles[c].varMetric.hidden = true;
        }
      }

      renderChart(cond);
      updateTooltip(cond);

      const spriteUrl = currentSpriteUrl(cond);
      const variantOrder = shuffledVariantOrder(numVariants, state.shuffleCount);
      loadSprite(spriteUrl, function (img) {
        if (currentSpriteUrl(currentCondition()) !== spriteUrl) return;
        for (let c = 0; c < 26; c += 1) {
          drawTileSheet(tiles[c].canvas, img, state.genIndex, c, variantOrder);
        }
        renderWord(img);
      });
    }

    function syncCondition() {
      stopPlay();
      state.hoverIndex = null;
      render();
    }

    function stopPlay() {
      state.playing = false;
      if (state.timerId !== null) {
        window.clearInterval(state.timerId);
        state.timerId = null;
      }
      playBtn.textContent = "Play";
      playBtn.setAttribute("aria-label", "Play generations");
    }

    function startPlay() {
      const cond = currentCondition();
      if (cond.generations.length <= 1) return;
      if (state.genIndex >= cond.generations.length - 1) {
        state.genIndex = 0;
        render();
      }
      state.playing = true;
      playBtn.textContent = "Pause";
      playBtn.setAttribute("aria-label", "Pause generations");
      const reduceMotion = Boolean(reducedMotionQuery.matches);
      const intervalMs = reduceMotion ? 1200 : 450;

      state.timerId = window.setInterval(function () {
        const current = currentCondition();
        if (state.genIndex + 1 < current.generations.length) {
          state.genIndex += 1;
          render();
        } else if (reduceMotion) {
          stopPlay();
        } else {
          state.genIndex = 0;
          render();
        }
      }, intervalMs);
    }

    playBtn.addEventListener("click", function () {
      if (state.playing) {
        stopPlay();
      } else {
        startPlay();
      }
    });

    genSlider.addEventListener("input", function () {
      stopPlay();
      state.genIndex = Number(genSlider.value);
      render();
    });

    shuffleBtn.addEventListener("click", function () {
      const cond = currentCondition();
      const spriteCount = cond.sprites ? cond.sprites.length : 1;
      if (spriteCount > 1) {
        state.seedIndex = (state.seedIndex + 1) % spriteCount;
      }
      state.shuffleCount += 1;
      render();
    });

    wordInput.addEventListener("input", function () {
      const cleaned = cleanWord(wordInput.value);
      if (wordInput.value !== cleaned) {
        wordInput.value = cleaned;
      }
      state.word = cleaned;
      const cond = currentCondition();
      const spriteUrl = currentSpriteUrl(cond);
      loadSprite(spriteUrl, function (img) {
        if (currentSpriteUrl(currentCondition()) === spriteUrl) {
          renderWord(img);
        }
      });
    });

    trendChart.addEventListener("pointermove", function (ev) {
      const cond = currentCondition();
      const idx = indexFromPointer(ev, cond);
      if (state.hoverIndex !== idx) {
        state.hoverIndex = idx;
        renderChart(cond);
      }
      updateTooltip(cond);
    });

    trendChart.addEventListener("pointerleave", function () {
      if (state.hoverIndex !== null) {
        state.hoverIndex = null;
        const cond = currentCondition();
        renderChart(cond);
        updateTooltip(cond);
      }
    });

    trendChart.addEventListener("click", function (ev) {
      const cond = currentCondition();
      if (cond.generations.length <= 1) return;
      stopPlay();
      state.genIndex = indexFromPointer(ev, cond);
      render();
    });

    document.addEventListener("keydown", function (ev) {
      const tag = ev.target && ev.target.tagName ? ev.target.tagName.toUpperCase() : "";
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      const cond = currentCondition();
      const maxIdx = cond.generations.length - 1;
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stopPlay();
        state.genIndex = Math.min(maxIdx, state.genIndex + 1);
        render();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stopPlay();
        state.genIndex = Math.max(0, state.genIndex - 1);
        render();
      } else if (ev.key === "Home") {
        ev.preventDefault();
        stopPlay();
        state.genIndex = 0;
        render();
      } else if (ev.key === "End") {
        ev.preventDefault();
        stopPlay();
        state.genIndex = maxIdx;
        render();
      } else if (ev.key === " ") {
        ev.preventDefault();
        if (state.playing) {
          stopPlay();
        } else {
          startPlay();
        }
      }
    });

    window.addEventListener("resize", function () {
      renderChart(currentCondition());
    });

    render();
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
})();
