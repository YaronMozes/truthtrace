const langFilterEl = document.getElementById("langFilter");
const daysFilterEl = document.getElementById("daysFilter");
const refreshBtnEl = document.getElementById("refreshBtn");
const statusEl = document.getElementById("status");
const storiesMetaEl = document.getElementById("storiesMeta");

const kpiRelevantEl = document.getElementById("kpiRelevant");
const kpiSourcesEl = document.getElementById("kpiSources");
const kpiRatioEl = document.getElementById("kpiRatio");
const kpiUpdatedEl = document.getElementById("kpiUpdated");

const storiesListEl = document.getElementById("storiesList");
const sourcesBodyEl = document.getElementById("sourcesBody");
const timelineChartEl = document.getElementById("timelineChart");
const runSummaryEl = document.getElementById("runSummary");
const opsKpiRowEl = document.getElementById("opsKpiRow");
const runsBodyEl = document.getElementById("runsBody");
const anomalySummaryEl = document.getElementById("anomalySummary");
const anomaliesListEl = document.getElementById("anomaliesList");
const sourceHealthSummaryEl = document.getElementById("sourceHealthSummary");
const sourceHealthListEl = document.getElementById("sourceHealthList");

function clearChildren(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
}

function setStatus(text, type = "info") {
  statusEl.textContent = text;
  statusEl.classList.remove("loading", "error", "success");
  statusEl.classList.add(type);
}

function relativeTime(iso) {
  if (!iso) return "unknown";
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return "unknown";
  const diff = Date.now() - t;
  if (diff < 60_000) return "just now";
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)}m ago`;
  if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)}h ago`;
  return `${Math.floor(diff / 86_400_000)}d ago`;
}

function formatDateIL(isoDate) {
  if (!isoDate) return "";
  const timestamp = Date.parse(`${isoDate}T12:00:00Z`);
  if (Number.isNaN(timestamp)) return isoDate;
  const dt = new Date(timestamp);
  return dt.toLocaleDateString("he-IL", {
    day: "2-digit",
    month: "2-digit",
    timeZone: "Asia/Jerusalem",
  });
}

function languageLabel(code) {
  const labels = { en: "EN", he: "HE", ar: "AR" };
  return labels[code] || code || "-";
}

function healthLabel(status) {
  const labels = {
    healthy: "Healthy",
    low_relevance: "Low relevance",
    no_data: "No data",
    degraded: "Degraded",
    stale: "Stale",
    down: "Down",
  };
  return labels[status] || status || "Unknown";
}

function isRtlLang(code) {
  return code === "he" || code === "ar";
}

function textDir(text, fallback = "ltr") {
  const value = String(text || "").trim();
  if (!value) return fallback;
  return /[\u0590-\u05FF\u0600-\u06FF]/.test(value) ? "rtl" : "ltr";
}

function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value <= 0) return "-";
  const whole = Math.round(value);
  if (whole < 60) return `${whole}s`;
  if (whole < 3600) return `${Math.floor(whole / 60)}m ${whole % 60}s`;
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  return `${h}h ${m}m`;
}

function addOpsChip(text) {
  const chip = document.createElement("span");
  chip.className = "ops-chip";
  chip.textContent = text;
  opsKpiRowEl.appendChild(chip);
}

function renderKpis(overview) {
  kpiRelevantEl.textContent = String(overview.relevant_articles ?? 0);
  kpiSourcesEl.textContent = `${overview.sources_with_relevant ?? 0} / ${overview.active_sources ?? 0}`;
  kpiRatioEl.textContent = `${overview.relevance_ratio ?? 0}%`;
  kpiUpdatedEl.textContent = relativeTime(overview.latest_fetch_at || overview.latest_relevant_at);
}

function makeToneBadge(tone) {
  const span = document.createElement("span");
  span.className = `badge tone ${tone || "neutral"}`;
  span.textContent = tone || "neutral";
  return span;
}

function makeFrameBadge(frameLabel) {
  const span = document.createElement("span");
  span.className = "badge frame";
  span.textContent = frameLabel || "Mixed";
  return span;
}

function renderStories(stories, windowDays) {
  clearChildren(storiesListEl);
  storiesMetaEl.textContent = `${stories.length} clusters | ${windowDays} day window`;

  if (!stories.length) {
    const empty = document.createElement("li");
    empty.className = "story-card empty";
    empty.textContent = "No Israel-focused story clusters found in this window yet.";
    storiesListEl.appendChild(empty);
    return;
  }

  stories.forEach((story) => {
    const card = document.createElement("li");
    card.className = "story-card";
    const storyRtl = isRtlLang(story.lang);
    card.classList.toggle("rtl-lang", storyRtl);

    const head = document.createElement("div");
    head.className = "story-head";

    const title = document.createElement("h3");
    title.className = "story-title";
    title.dir = storyRtl ? "rtl" : "ltr";
    title.textContent = story.title || "Untitled story";
    head.appendChild(title);

    const meta = document.createElement("div");
    meta.className = "story-meta";
    meta.dir = "ltr";
    const divergenceScore = Number.isFinite(story.divergence_score) ? story.divergence_score : 0;
    const divergenceLevel = story.divergence_level || "low";
    const purity = Number.isFinite(story.language_purity_pct) ? story.language_purity_pct : 100;
    meta.textContent =
      `${story.source_count || 0} src | ${story.article_count || 0} art | ` +
      `${languageLabel(story.lang)} | purity ${purity}% | ${relativeTime(story.recent_at)} | ` +
      `div ${divergenceScore}% ${divergenceLevel}`;
    head.appendChild(meta);

    card.appendChild(head);

    const summary = document.createElement("p");
    summary.className = "story-summary";
    const summaryText = story.summary || "";
    summary.dir = textDir(summaryText, storyRtl ? "rtl" : "ltr");
    summary.textContent = summaryText;
    card.appendChild(summary);

    const termsRow = document.createElement("div");
    termsRow.className = "terms-row";
    termsRow.dir = storyRtl ? "rtl" : "ltr";
    (story.key_terms || []).forEach((term) => {
      const chip = document.createElement("span");
      chip.className = "term-chip";
      chip.textContent = term;
      termsRow.appendChild(chip);
    });
    card.appendChild(termsRow);

    const perspectiveList = document.createElement("div");
    perspectiveList.className = "perspective-list";

    (story.perspectives || []).forEach((perspective) => {
      const item = document.createElement("article");
      item.className = "perspective-item";
      const perspectiveRtl = isRtlLang(perspective.lang);

      const itemTop = document.createElement("div");
      itemTop.className = "perspective-top";

      const source = document.createElement("span");
      source.className = "source-pill";
      source.dir = "ltr";
      source.textContent = `${perspective.source || "Unknown"} (${languageLabel(perspective.lang)})`;
      itemTop.appendChild(source);

      itemTop.appendChild(makeFrameBadge(perspective.frame_label));
      itemTop.appendChild(makeToneBadge(perspective.tone));
      item.appendChild(itemTop);

      const snippetText = (perspective.snippet || "").trim();
      const snippetFullText = (perspective.snippet_full || snippetText).trim();
      const snippetTruncated = Boolean(
        perspective.snippet_truncated &&
        snippetText &&
        snippetFullText &&
        snippetFullText !== snippetText,
      );
      const titleText = (perspective.title || "").trim().toLowerCase();
      if (snippetText && snippetText.toLowerCase() !== titleText) {
        const snippet = document.createElement("p");
        snippet.className = "perspective-snippet";
        snippet.dir = textDir(snippetText, perspectiveRtl ? "rtl" : "ltr");
        snippet.classList.toggle("rtl-text", snippet.dir === "rtl");
        if (snippetTruncated) {
          const snippetTextSpan = document.createElement("span");
          snippetTextSpan.className = "snippet-text";
          snippetTextSpan.textContent = snippetText;
          snippet.appendChild(snippetTextSpan);

          snippet.appendChild(document.createTextNode(" "));
          const toggle = document.createElement("button");
          toggle.type = "button";
          toggle.className = "snippet-toggle";
          toggle.textContent = "Show more";

          let expanded = false;
          toggle.addEventListener("click", () => {
            expanded = !expanded;
            snippetTextSpan.textContent = expanded ? snippetFullText : snippetText;
            snippet.classList.toggle("expanded", expanded);
            snippet.dir = textDir(snippetTextSpan.textContent, perspectiveRtl ? "rtl" : "ltr");
            snippet.classList.toggle("rtl-text", snippet.dir === "rtl");
            toggle.textContent = expanded ? "Show less" : "Show more";
          });
          snippet.appendChild(toggle);
        } else {
          snippet.textContent = snippetText;
        }

        item.appendChild(snippet);
      }

      if (perspective.url) {
        const link = document.createElement("a");
        link.href = perspective.url;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.className = "perspective-link";
        link.dir = textDir(perspective.title || "", perspectiveRtl ? "rtl" : "ltr");
        link.classList.toggle("rtl-text", link.dir === "rtl");
        link.textContent = perspective.title || "Open article";
        item.appendChild(link);
      }

      perspectiveList.appendChild(item);
    });

    card.appendChild(perspectiveList);
    storiesListEl.appendChild(card);
  });
}

function renderSources(sources) {
  clearChildren(sourcesBodyEl);

  if (!sources.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.textContent = "No source metrics yet.";
    row.appendChild(cell);
    sourcesBodyEl.appendChild(row);
    return;
  }

  sources.forEach((source) => {
    const row = document.createElement("tr");

    const sourceCell = document.createElement("td");
    sourceCell.textContent = source.source || "Unknown";
    row.appendChild(sourceCell);

    const langCell = document.createElement("td");
    langCell.textContent = languageLabel(source.lang);
    row.appendChild(langCell);

    const countCell = document.createElement("td");
    countCell.textContent = String(source.relevant_count ?? 0);
    row.appendChild(countCell);

    const toneCell = document.createElement("td");
    toneCell.textContent = source.positioning || "Mixed / neutral";
    row.appendChild(toneCell);

    const frameCell = document.createElement("td");
    frameCell.textContent = source.dominant_frame_label || "Mixed";
    row.appendChild(frameCell);

    sourcesBodyEl.appendChild(row);
  });
}

function renderTimeline(points) {
  clearChildren(timelineChartEl);

  if (!points.length) {
    timelineChartEl.textContent = "No timeline data yet.";
    return;
  }

  const maxTotal = Math.max(...points.map((point) => point.total || 0), 1);

  points.forEach((point) => {
    const column = document.createElement("div");
    column.className = "timeline-col";

    const bar = document.createElement("div");
    bar.className = "timeline-bar";
    const visualHeight = Math.max(12, Math.round(((point.total || 0) / maxTotal) * 140));
    bar.style.height = `${visualHeight}px`;

    const total = point.total || 0;
    if (total > 0) {
      ["critical", "neutral", "supportive"].forEach((tone) => {
        const value = point[tone] || 0;
        if (!value) return;
        const segment = document.createElement("span");
        segment.className = `segment ${tone}`;
        segment.style.height = `${(value / total) * 100}%`;
        bar.appendChild(segment);
      });
    }

    const label = document.createElement("div");
    label.className = "timeline-label";
    label.textContent = formatDateIL(point.date);

    const totalLabel = document.createElement("div");
    totalLabel.className = "timeline-total";
    totalLabel.textContent = String(total);

    column.title = `${formatDateIL(point.date)}: ${total} relevant articles`;
    column.appendChild(totalLabel);
    column.appendChild(bar);
    column.appendChild(label);
    timelineChartEl.appendChild(column);
  });
}

function renderOps(ops) {
  clearChildren(runsBodyEl);
  clearChildren(anomaliesListEl);
  clearChildren(opsKpiRowEl);

  if (!ops || !ops.available) {
    runSummaryEl.textContent = "Pipeline run data is not available yet.";
    anomalySummaryEl.textContent = "Anomaly data is not available yet.";
    return;
  }

  const latest = ops.latest_run;
  if (latest) {
    runSummaryEl.textContent =
      `Run #${latest.id} ${latest.status} | seen ${latest.entries_seen} | ` +
      `inserted ${latest.inserted_new} | relevant ${latest.relevant_flagged} | ` +
      `anomalies ${latest.anomalies_count} | duration ${formatDuration(latest.duration_sec)}`;
  } else {
    runSummaryEl.textContent = "No runs yet.";
  }

  const runKpis = ops.kpis || {};
  if (Number(runKpis.total_runs || 0) > 0) {
    addOpsChip(`Success ${runKpis.success_rate_pct ?? 0}%`);
    addOpsChip(`Avg duration ${formatDuration(runKpis.avg_duration_sec)}`);
    addOpsChip(`Max duration ${formatDuration(runKpis.max_duration_sec)}`);
    addOpsChip(`Avg anomalies/run ${runKpis.avg_anomalies_per_run ?? 0}`);
    addOpsChip(`Avg seen/run ${Math.round(Number(runKpis.avg_entries_seen || 0))}`);
  }

  const runs = ops.recent_runs || [];
  if (!runs.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 7;
    cell.textContent = "No run history yet.";
    row.appendChild(cell);
    runsBodyEl.appendChild(row);
  } else {
    runs.slice(0, 10).forEach((run) => {
      const row = document.createElement("tr");
      [
        run.id,
        run.status,
        formatDuration(run.duration_sec),
        run.entries_seen,
        run.inserted_new,
        run.relevant_flagged,
        run.anomalies_count,
      ].forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = String(value ?? "-");
        row.appendChild(cell);
      });
      runsBodyEl.appendChild(row);
    });
  }

  const severityCounts = (ops.severity_counts || []);
  const topSources = (ops.top_anomaly_sources || [])
    .slice(0, 3)
    .map((entry) => `${entry.source_name}: ${entry.count}`)
    .join(" | ");
  const severityTextBase = severityCounts.length
    ? severityCounts.map((entry) => `${entry.severity}: ${entry.count}`).join(" | ")
    : "No recent anomalies.";
  anomalySummaryEl.textContent = topSources
    ? `${severityTextBase} | noisy sources: ${topSources}`
    : severityTextBase;

  const anomalies = ops.recent_anomalies || [];
  if (!anomalies.length) {
    const item = document.createElement("li");
    item.className = "anomaly-item";
    item.textContent = "No recent anomalies.";
    anomaliesListEl.appendChild(item);
  } else {
    anomalies.slice(0, 8).forEach((anomaly) => {
      const item = document.createElement("li");
      item.className = "anomaly-item";

      const head = document.createElement("div");
      head.className = "anomaly-head";
      head.textContent =
        `${anomaly.severity.toUpperCase()} | ${anomaly.source_name} | ${relativeTime(anomaly.detected_at)}`;
      item.appendChild(head);

      const body = document.createElement("div");
      body.className = "anomaly-body";
      body.textContent = anomaly.message || anomaly.anomaly_type || "Anomaly detected.";
      item.appendChild(body);

      anomaliesListEl.appendChild(item);
    });
  }
}

function renderSourceHealth(sourceHealth) {
  clearChildren(sourceHealthListEl);

  if (!sourceHealth || !sourceHealth.available) {
    sourceHealthSummaryEl.textContent = "Source health is not available yet.";
    return;
  }

  const summary = sourceHealth.summary || {};
  const statusCounts = (summary.status_counts || [])
    .map((entry) => `${healthLabel(entry.status)}: ${entry.count}`)
    .join(" | ");
  sourceHealthSummaryEl.textContent =
    `${summary.unhealthy_sources || 0} unhealthy / ${summary.total_sources || 0} enabled sources` +
    (statusCounts ? ` | ${statusCounts}` : "");

  const items = (sourceHealth.items || [])
    .filter((item) => item.status !== "healthy")
    .slice(0, 10);

  if (!items.length) {
    const li = document.createElement("li");
    li.className = "anomaly-item health-item status-healthy";
    li.textContent = "All enabled sources are currently healthy.";
    sourceHealthListEl.appendChild(li);
    return;
  }

  items.forEach((item) => {
    const li = document.createElement("li");
    li.className = `anomaly-item health-item status-${item.status || "unknown"}`;

    const head = document.createElement("div");
    head.className = "anomaly-head";
    const insertAge = Number.isFinite(item.hours_since_last_insert)
      ? `${item.hours_since_last_insert}h since insert`
      : "no insert in window";
    head.textContent =
      `${healthLabel(item.status).toUpperCase()} | ${item.source_name} (${languageLabel(item.lang)}) | ${insertAge}`;
    li.appendChild(head);

    const body = document.createElement("div");
    body.className = "anomaly-body";
    body.textContent = item.status_reason || "Source health warning.";
    li.appendChild(body);

    const detail = document.createElement("div");
    detail.className = "anomaly-head";
    detail.textContent =
      `runs ${item.runs_observed || 0} | feed ok ${item.feed_success_pct || 0}% | ` +
      `avg seen ${item.avg_entries_seen || 0} | avg inserted ${item.avg_inserted || 0} | ` +
      `no-new streak ${item.no_new_streak || 0}`;
    li.appendChild(detail);

    sourceHealthListEl.appendChild(li);
  });
}

async function loadDashboard() {
  const lang = langFilterEl.value;
  const days = daysFilterEl.value;

  refreshBtnEl.disabled = true;
  setStatus("Refreshing Israel coverage dashboard...", "loading");

  try {
    const params = new URLSearchParams({ lang, days, story_limit: "8", per_story: "5", source_limit: "20" });
    const response = await fetch(`/dashboard?${params.toString()}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    renderKpis(data.overview || {});
    renderStories(data.stories || [], data.days || Number(days));
    renderSources(data.sources || []);
    renderTimeline(data.timeline || []);
    renderOps(data.ops || {});
    renderSourceHealth(data.source_health || {});

    const removed = Number(data?.overview?.duplicates_removed || 0);
    const dedupeText = removed > 0 ? ` Removed ${removed} duplicate feed items.` : "";
    setStatus(
      `Dashboard ready.${dedupeText} Last refresh ${relativeTime(data.generated_at)}.`,
      "success",
    );
  } catch (error) {
    setStatus(`Could not load dashboard: ${error.message}`, "error");
    sourceHealthSummaryEl.textContent = "Source health is not available yet.";
    clearChildren(sourceHealthListEl);
  } finally {
    refreshBtnEl.disabled = false;
  }
}

refreshBtnEl.addEventListener("click", loadDashboard);
langFilterEl.addEventListener("change", loadDashboard);
daysFilterEl.addEventListener("change", loadDashboard);

loadDashboard();
setInterval(loadDashboard, 120000);
