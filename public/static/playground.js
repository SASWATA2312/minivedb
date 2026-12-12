"use strict";

const byId = id => document.getElementById(id);
const names = {exact: "Exact cosine", hnsw: "HNSW", keyword: "Keyword", hybrid: "Hybrid RRF"};
const colors = {exact: "#b9e17f", hnsw: "#87e5d3", keyword: "#f2cc7c", hybrid: "#d4b7ff"};
const passageMap = new PassageMap(byId("map"), inspect);
let benchmarkRequest;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let documentData, result, selected, activeMode = "exact";
let busy = false, objectUrl, activeFile;
const hosted = document.body.dataset.hosted === "yes";
const fileLimitMb = Number(document.body.dataset.fileLimitMb);

async function request(url, body) {
  const options = {};
  if (body instanceof FormData) {
    Object.assign(options, {method: "POST", body});
  } else if (body) {
    Object.assign(options, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  }
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "The local server could not complete this request.");
  return data;
}

function querySource(url, payload) {
  if (!hosted || !activeFile) return request(url, payload);
  const form = new FormData();
  form.append("query", JSON.stringify(payload));
  form.append("file", activeFile);
  return request(url, form);
}

function status(message, working = false, error = false) {
  byId("status").textContent = message;
  byId("status").className = working ? "busy" : error ? "error" : "";
}

function lock(value) {
  busy = value;
  byId("file").disabled = byId("sample").disabled = value;
  byId("run").disabled = value || !documentData;
  byId("k").disabled = value;
  for (const button of byId("modes").children) button.disabled = value;
}

function reveal(element) {
  element.hidden = false;
  element.classList.remove("reveal");
  void element.offsetWidth;
  element.classList.add("reveal");
}

async function openFile(file) {
  if (busy) return;
  if (file && file.size > fileLimitMb * 1024 * 1024) {
    status("Choose a file of " + fileLimitMb + " MB or less.", false, true);
    return;
  }
  const question = byId("question");
  const previousQuestion = question.value, previousPlaceholder = question.placeholder;
  const previousName = byId("filename").textContent, previousHint = byId("filehint").textContent;
  const panels = [byId("response"), byId("explorer")];
  const previousVisibility = panels.map(panel => panel.hidden);
  const pendingPreview = file?.type.startsWith("image/") ? URL.createObjectURL(file) : null;
  lock(true);
  panels.forEach(panel => { panel.hidden = true; });
  byId("filename").textContent = file?.name || "Sample PDF";
  byId("filehint").textContent = "Preparing passages and vectors…";
  setPreview(pendingPreview);
  drop.classList.add("preparing");
  question.value = "";
  question.placeholder = "You can type your question while the file opens";
  status("Preparing your file locally…", true);
  question.focus();
  try {
    let data;
    if (file) {
      const form = new FormData();
      form.append("file", file);
      data = await request("/playground/documents", form);
    } else {
      data = await request("/playground/map");
    }
    documentData = data;
    activeFile = file;
    result = null;
    selected = null;
    activeMode = "exact";
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = file && data.kind === "image" ? pendingPreview || URL.createObjectURL(file) : null;
    setPreview(objectUrl);
    byId("filename").textContent = data.name;
    byId("filehint").textContent = "Click or drop another file to replace";
    byId("file-status").textContent = data.chunks.length + (data.chunks.length === 1 ? " passage" : " passages");
    const options = data.chunks.map((chunk, index) => new Option("Passage " + (index + 1), chunk.id));
    byId("chunk").replaceChildren(...options);
    question.placeholder = !file ? "What is overfitting?" : data.kind === "image" ? "What can you see in this image?" : "What would you like to know about this PDF?";
    status("Ready for your question.");
  } catch (error) {
    byId("filename").textContent = previousName;
    byId("filehint").textContent = previousHint;
    setPreview(objectUrl);
    question.placeholder = previousPlaceholder;
    if (!question.value) question.value = previousQuestion;
    panels.forEach((panel, index) => { panel.hidden = previousVisibility[index]; });
    status(error.message + (documentData ? " Your previous source is still open." : ""), false, true);
  } finally {
    if (pendingPreview && pendingPreview !== objectUrl) URL.revokeObjectURL(pendingPreview);
    drop.classList.remove("preparing");
    byId("file").value = "";
    lock(false);
  }
}

function setPreview(url) {
  const preview = byId("preview");
  preview.hidden = !url;
  byId("drop").querySelector(".paper").hidden = Boolean(url);
  if (url && preview.src !== url) preview.src = url;
  if (!url) preview.removeAttribute("src");
}

byId("preview").onerror = () => {
  byId("preview").hidden = true;
  byId("drop").querySelector(".paper").hidden = false;
};
byId("sample").onclick = () => openFile(null);
byId("file").onchange = event => { if (event.target.files.length) openFile(event.target.files[0]); };
const drop = byId("drop");
for (const type of ["dragover", "drop"]) window.addEventListener(type, event => event.preventDefault());
drop.ondragover = () => { if (!busy) drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  drop.classList.remove("over");
  const file = event.dataTransfer.files[0];
  if (file) openFile(file);
};

function infoFor(chunk) {
  return chunk.origin || ("Page " + chunk.page);
}

function inspect(id) {
  const chunk = documentData.chunks.find(item => item.id === id);
  if (!chunk) return;
  selected = id;
  byId("chunk").value = id;
  byId("source").textContent = infoFor(chunk) + " · " + documentData.name;
  byId("passage").textContent = chunk.text;
  for (const hit of byId("hits").children) hit.setAttribute("aria-pressed", String(hit.dataset.id === id));
  passageMap.select(id);
}

const formatPercent = value => value === null ? "—" : (value * 100).toFixed(1) + "%";

function showBenchmark() {
  if (benchmarkRequest) return;
  benchmarkRequest = request("/playground/benchmark").then(report => {
    for (const [algorithm, metrics] of Object.entries(report.algorithms)) {
      const label = byId("modes").querySelector('[data-mode="' + algorithm + '"] .bench');
      label.textContent = "Bench avg " + metrics.mean_ms.toFixed(3) + " ms";
      label.nextElementSibling.textContent = "Bench p95 " + metrics.p95_ms.toFixed(3) + " ms";
    }
    byId("benchmark-note").textContent =
      "Benchmark · " + report.document + " · " + report.passages + " passages · " +
      report.questions + " questions, " + report.runs_per_algorithm + " timed runs per mode at k = " +
      report.top_k + " · HNSW mean Recall@10 " + formatPercent(report.mean_hnsw_recall_at_10) +
      ". Timings exclude embedding and answer generation.";
  }).catch(() => {
    byId("benchmark-note").textContent = "The sample benchmark is unavailable.";
    benchmarkRequest = null;
  });
}

function showAnswer(answer) {
  byId("answerTitle").textContent = answer.used_passage_fallback ? "Retrieved passages" : "Answer";
  byId("asked").textContent = result.question;
  byId("answerMethod").textContent = answer.answer_method || names[activeMode];
  const target = byId("answer");
  target.replaceChildren();
  const quote = document.createElement("p");
  quote.className = answer.used_passage_fallback ? "" : "quote";
  quote.textContent = answer.answer;
  target.append(quote);
  for (const [index, passage] of answer.passages.entries()) {
    const detail = document.createElement("details"), title = document.createElement("summary"), text = document.createElement("p");
    title.textContent = passage.source;
    text.textContent = passage.text;
    detail.open = index === 0;
    detail.append(title, text);
    target.append(detail);
  }
  if (!answer.passages.length && answer.sources.length) {
    const source = document.createElement("p");
    source.className = "citation";
    source.textContent = "Source · " + answer.sources.join(" · ");
    target.append(source);
  }
  reveal(byId("response"));
}

function showMap() {
  const {data} = result;
  byId("map-description").textContent = documentData.kind === "image"
    ? "Each dot represents image text or a model-generated description. Select a dot to read it."
    : "Each dot represents a PDF passage. Select a dot to read it.";
  byId("map-count").textContent = documentData.chunks.length + " vectors · " + documentData.dimension + " dimensions";
  for (const button of byId("modes").children) {
    const mode = button.dataset.mode;
    button.setAttribute("aria-pressed", String(mode === activeMode));
    button.querySelector(".live").textContent = "Live " + data.algorithms[mode].ms.toFixed(3) + " ms";
  }
  const {recall_at_10: recall, recall_reference_count: count} = data;
  byId("recall").textContent = "Live HNSW Recall@10 " + formatPercent(recall) +
    " · compared with " + count + " exact " + (count === 1 ? "match" : "matches");
  const hits = data.algorithms[activeMode].hits;
  const exact = data.algorithms.exact.hits;
  const sameOrder = activeMode !== "exact" && hits.length === exact.length &&
    hits.every((hit, index) => hit.id === exact[index].id);
  byId("ranking-note").textContent = sameOrder ? "Same ranked matches as exact cosine." : "";
  byId("match-key").style.setProperty("--match-color", colors[activeMode]);
  passageMap.setScene(documentData.chunks, data.point, hits, colors[activeMode]);
  byId("hits").replaceChildren();
  for (const [index, hit] of hits.entries()) {
    const chunk = documentData.chunks.find(item => item.id === hit.id);
    const button = document.createElement("button");
    button.className = "hit";
    button.dataset.id = hit.id;
    button.textContent = (index + 1) + " · " + infoFor(chunk) + " · " + hit.score.toFixed(4);
    button.onclick = () => inspect(hit.id);
    byId("hits").append(button);
  }
  if (!hits.length) byId("hits").textContent = "No matches for this search mode.";
  if (byId("explorer").hidden) reveal(byId("explorer"));
  inspect(hits[0]?.id || documentData.chunks[0].id);
}

async function answerWith(mode, next) {
  activeMode = mode;
  result = next;
  showMap();
  if (!next.answers[mode]) {
    const answer = byId("answer");
    byId("answerTitle").textContent = "Answer";
    byId("answerMethod").textContent = "";
    byId("asked").textContent = next.question;
    answer.textContent = "Reading the matches…";
    byId("response").hidden = false;
    status("Matches ready. Preparing the answer…", true);
    try {
      const pending = querySource("/ask", {
        question: next.question, top_k: next.k, algorithm: mode, document_id: documentData.document_id
      });
      showBenchmark();
      next.answers[mode] = await pending;
    } catch (error) {
      answer.textContent = error.message;
      throw error;
    }
  }
  showAnswer(next.answers[mode]);
  status("Search complete.");
}

for (const [mode, name] of Object.entries(names)) {
  const button = document.createElement("button");
  button.className = "mode";
  button.dataset.mode = mode;
  const title = document.createElement("strong"), live = document.createElement("span");
  const bench = document.createElement("span"), p95 = document.createElement("span");
  title.textContent = name;
  live.className = "live";
  bench.className = p95.className = "bench";
  bench.textContent = "Benchmark pending";
  button.style.setProperty("--mode-color", colors[mode]);
  button.append(title, live, bench, p95);
  button.onclick = async () => {
    if (busy || (mode === activeMode && result.answers[mode])) return;
    lock(true);
    try { await answerWith(mode, result); }
    catch (error) { status(error.message, false, true); }
    finally { lock(false); }
  };
  byId("modes").append(button);
}

byId("ask").onsubmit = async event => {
  event.preventDefault();
  if (busy || !documentData) return;
  const question = byId("question").value.trim(), k = Number(byId("k").value);
  if (!question) { byId("question").focus(); return; }
  lock(true);
  status("Comparing four search algorithms…", true);
  try {
    const data = await querySource("/playground/search", {question, top_k: k, document_id: documentData.document_id});
    const pending = answerWith(activeMode, {question, k, data, answers: {}});
    if (byId("response").getBoundingClientRect().top > window.innerHeight - 100) {
      byId("response").scrollIntoView({block: "start", behavior: reduceMotion.matches ? "instant" : "smooth"});
    }
    await pending;
  } catch (error) { status(error.message, false, true); }
  finally { lock(false); }
};
byId("question").onkeydown = event => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) byId("ask").requestSubmit();
};
byId("k").onchange = () => {
  if (result?.question === byId("question").value.trim()) byId("ask").requestSubmit();
};
byId("chunk").onchange = event => inspect(event.target.value);
byId("replay").onclick = () => passageMap.replay();
byId("reset-view").onclick = () => passageMap.reset();
byId("zoom-in").onclick = () => passageMap.zoom(1.17);
byId("zoom-out").onclick = () => passageMap.zoom(1 / 1.17);
