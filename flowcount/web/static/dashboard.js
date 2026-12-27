// FlowCount's dashboard. Plain JavaScript, no build step.
//
// The server sends the latest numbers five times a second, and show() puts them
// on the page. The second half of this file is the editor for lines and zones.

"use strict";

const $ = (id) => document.getElementById(id);

// Make an element. Children are added as text, so the name of a file or a line
// can't inject HTML.
function build(namespace, tag, attributes, children) {
  const element = document.createElementNS(namespace, tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (value !== null) element.setAttribute(name, value);
  }
  element.append(...children);
  return element;
}
const html = (tag, attributes, ...children) =>
  build("http://www.w3.org/1999/xhtml", tag, attributes, children);
const svg = (tag, attributes, ...children) =>
  build("http://www.w3.org/2000/svg", tag, attributes, children);

const minutes = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
const timeOfDay = (seconds) => new Date(seconds * 1000).toLocaleTimeString();
const hourMinute = (seconds) =>
  new Date(seconds * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

let isCamera = true; // a video has its own clock, which starts at 0:00
let layout = null; // the lines and zones in use, as the server sent them

const NOTICES = {
  warming: "Loading the model. The first run also downloads it.",
  "no signal": "No picture from the camera. Still trying.",
  finished: "The video has ended. These are its final counts.",
};

// Screen readers read a text aloud whenever it is set, so only set it if it is new.
const setText = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };

function show(stats) {
  isCamera = stats.mode === "camera";
  setText("source", stats.source);
  setText("status", statusLine(stats));
  $("status").classList.toggle("bad", ["error", "no signal"].includes(stats.status));
  let notice = NOTICES[stats.status];
  if (stats.status === "error") notice = stats.error;
  if (stats.status === "finished" && stats.mode === "sample") notice = "The clip has ended. It starts again in a moment.";
  setText("notice", notice ?? "");
  $("notice").hidden = !notice || editing();
  $("credit").hidden = stats.mode !== "sample" || editing();

  if (!stats.counts) return; // nothing counted yet
  $("counts").hidden = false;
  $("history").hidden = !stats.lines.length && !stats.history.some(([, ins, outs]) => ins + outs);
  if (changed("since", stats.since)) lastAlert.time = null; // counted again, so times repeat
  showEvents(stats.events);
  showSigns(stats.lines, stats.zones);
  showClasses(stats.counts.by_class, stats.lines.length);
  showHistory(stats.history, stats.column_s, stats.duration);
}

function statusLine(stats) {
  if (stats.status !== "ok") return { warming: "Starting", finished: "Finished", "no signal": "No signal", error: "Problem" }[stats.status];
  let text;
  if (isCamera) text = `Counting since ${hourMinute(stats.since)}`;
  else if (stats.duration) text = `${minutes(stats.time)} of ${minutes(stats.duration)}`;
  else text = minutes(stats.time);
  const speed = stats.fps < 10 ? stats.fps : Math.round(stats.fps);
  text += `, ${speed} frames a second`;
  if (stats.detect_every > 1) text += `, YOLO on 1 frame in ${stats.detect_every}`;
  return text;
}

// True if a value differs from the last call. Parts of the page are only redrawn then,
// so that selected text and scroll positions stay.
const drawn = {};
function changed(what, value) {
  const now = JSON.stringify(value);
  if (drawn[what] === now) return false;
  drawn[what] = now;
  return true;
}

// What a red zone sign says.
const REASONS = {
  dwell: "Long stay",
  stalled: "Vehicle standing still",
  intrusion: "Person inside",
  congestion: "Queue",
  debris: "Something on the road",
};

// Like road signs in the US: green for lines, blue for zones, and red for a wrong-way
// driver or an alert in a zone.
function showSigns(lines, zones) {
  const wrongWayLine = Date.now() < lastAlert.until ? lastAlert.line : null;
  if (!changed("signs", [lines, zones, wrongWayLine, layout?.lines])) return;
  const sign = (kind, name, ...content) =>
    html("section", { class: `sign ${kind}` }, html("div", {}, html("h2", {}, name), ...content));
  const number = (value, label, icon = "") =>
    html("div", {}, icon, html("dd", {}, value.toLocaleString()), html("dt", {}, label));

  const signs = [];
  for (const line of lines) {
    const angle = inwardAngle(layout?.lines.find((l) => l.name === line.name)?.points);
    const counts = html("dl", {}, number(line.in, "in", arrow(angle)), number(line.out, "out", arrow(angle + 180)));
    signs.push(sign(line.name === wrongWayLine ? "alert" : "line", line.name, counts));
  }
  for (const zone of zones) {
    const speedOrStay = zone.average_kmh === null || zone.alert
      ? number(minutes(Math.round(zone.longest_s)), "longest stay")
      : number(zone.average_kmh, "average km/h");
    const numbers = html("dl", {}, number(zone.inside, "inside"), speedOrStay);
    if (zone.alert) signs.push(sign("alert", zone.name, numbers, html("p", {}, REASONS[zone.alert])));
    else signs.push(sign("zone", zone.name, numbers));
  }
  $("signs").replaceChildren(...signs);
}

// A road-sign arrow that points up, 24 x 24.
const ARROW = "M12 2 L21 12 L16.5 12 L16.5 22 L7.5 22 L7.5 12 L3 12 Z";

// The same arrow, turned clockwise.
function arrow(degrees) {
  return svg(
    "svg",
    { viewBox: "0 0 24 24", "aria-hidden": "true" },
    svg("path", { d: ARROW, fill: "currentColor", transform: `rotate(${degrees} 12 12)` }),
  );
}

// The angle of "in": to the right when you go from the first point to the second.
function inwardAngle(points) {
  if (!points) return 180;
  const [[x1, y1], [x2, y2]] = points;
  return (Math.atan2(y1 - y2, x1 - x2) * 180) / Math.PI;
}

const ALERT_SHOWN_MS = 8000;
// line: the name, if somebody crossed it the wrong way. until: when to stop showing the alert.
const lastAlert = { line: null, time: null, until: 0 };

function showEvents(events) {
  const newest = events.findLast((event) => event.alert);
  if (newest && newest.time !== lastAlert.time) {
    const pageJustOpened = drawn.events === undefined;
    lastAlert.time = newest.time;
    lastAlert.line = newest.kind === "wrong_way" ? newest.where : null;
    if (!pageJustOpened) lastAlert.until = Date.now() + ALERT_SHOWN_MS;
    $("alert").textContent = newest.text;
  }
  $("alert").hidden = Date.now() >= lastAlert.until || editing();

  if (!changed("events", events)) return;
  $("events-empty").hidden = events.length > 0;
  $("events").replaceChildren(
    ...events.toReversed().map((event) =>
      html(
        "li", { class: event.alert ? "alert" : null },
        html("time", {}, isCamera ? timeOfDay(event.time) : minutes(event.time)),
        html("span", {}, event.text),
      ),
    ),
  );
}

const row = (...cells) => html("tr", {}, ...cells.map((cell) => html("td", {}, cell.toLocaleString())));

function showClasses(byClass, lines) {
  if (!changed("classes", [byClass, lines])) return;
  const types = Object.entries(byClass).sort(([, a], [, b]) => b.in + b.out - a.in - a.out);
  $("by-class").hidden = types.length === 0;
  $("by-class").tHead.rows[0].cells[0].textContent = lines > 1 ? "All lines together" : "Type";
  $("by-class").tBodies[0].replaceChildren(...types.map(([type, n]) => row(type, n.in, n.out)));
  $("by-class-empty").hidden = types.length > 0;
  $("by-class-empty").textContent = lines ? "Nothing has crossed a line yet." : "There is no counting line.";
}

function perColumn(seconds) {
  if (seconds === 60) return "per minute";
  if (seconds === 3600) return "per hour";
  return seconds < 60 ? `every ${seconds} seconds` : `every ${seconds / 60} minutes`;
}

// The chart of crossings over time: in above the axis, out below it, on one scale.
function showHistory(history, step, duration) {
  const width = $("chart").clientWidth;
  if (!width || !changed("history", [history, width])) return;
  const label = isCamera ? hourMinute : minutes;
  setText("history-title", `Crossings ${perColumn(step)}`);
  $("history-table").tBodies[0].replaceChildren(
    ...history.toReversed().map(([time, ins, outs]) => row(label(time), ins, outs)),
  );

  const left = 40, top = 8, bottom = 24, height = 170;
  const roundUp = (n) => [0, 5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500].find((end) => end >= n) ?? Math.ceil(n / 500) * 500;
  const most = (index) => Math.max(...history.map((column) => column[index]));
  const mostOut = roundUp(most(2)); // 0 on a one-way road, so there is no room for "out"
  let mostIn = roundUp(most(1));
  if (!mostIn && !mostOut) mostIn = 5; // nothing was counted yet
  const unit = (height - top - bottom) / (mostIn + mostOut);
  const zero = top + mostIn * unit;

  // The chart shows the whole length of a video, or at least the last 15 minutes of a camera.
  const newest = history.at(-1)[0];
  if (newest >= duration) duration = newest + step; // some videos don't say how long they are
  const columns = isCamera
    ? Math.min(60, Math.max(15, (newest - history[0][0]) / step + 1))
    : Math.ceil(duration / step);
  const first = isCamera ? newest - (columns - 1) * step : 0;
  const columnWidth = (width - left) / columns;
  const x = (time) => left + ((time - first) / step) * columnWidth;

  const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": $("history-title").textContent });
  for (const [value, way, y] of [[mostIn, "in", top], [mostOut, "out", zero + mostOut * unit]]) {
    if (!value) continue;
    chart.append(svg("line", { class: "grid", x1: left, x2: width, y1: y, y2: y }));
    if (value * unit < 32) continue; // too low for two lines of text
    chart.append(
      svg("text", { x: left - 8, y: y + 4, "text-anchor": "end" }, value),
      svg("text", { x: left - 8, y: (y + zero) / 2 + 4, "text-anchor": "end" }, way),
    );
  }
  for (const [time, ins, outs] of history) {
    if (time < first) continue; // older than the chart shows, after a long outage
    chart.append(
      svg("rect", { class: "in", x: x(time) + 1, y: zero - ins * unit, width: columnWidth - 2, height: ins * unit }),
      svg("rect", { class: "out", x: x(time) + 1, y: zero, width: columnWidth - 2, height: outs * unit }),
      svg("rect", {
        class: "hover", x: x(time), y: top, width: columnWidth, height: height - top - bottom,
        onpointerenter: () => tooltip(x(time) + columnWidth / 2, label(time), ins, outs),
        onpointerleave: () => $("tooltip")?.remove(),
      }),
    );
  }
  chart.append(svg("line", { class: "zero", x1: left, x2: width, y1: zero, y2: zero }));
  const apart = Math.ceil(80 / columnWidth); // a time under every column, or as many as there is room for
  for (let i = 0; left + i * columnWidth < width - 30; i += apart) {
    chart.append(svg("text", { x: left + i * columnWidth, y: height - 5 }, label(first + i * step)));
  }
  $("chart").replaceChildren(chart);
}

function tooltip(x, time, ins, outs) {
  $("tooltip")?.remove();
  const box = html(
    "div", { id: "tooltip" }, `${time}  `,
    html("strong", {}, String(ins)), " in, ", html("strong", {}, String(outs)), " out",
  );
  $("chart").append(box);
  box.style.left = `${Math.min(Math.max(0, x - box.offsetWidth / 2), $("chart").clientWidth - box.offsetWidth)}px`;
}

let view = "live";

function showPicture() {
  $("picture").alt = view === "heatmap" && !editing()
    ? "Heatmap: where vehicles spend their time"
    : "Live video with every tracked vehicle marked";
  $("heatmap-hint").hidden = view !== "heatmap" || editing();
  let address = "/video?";
  if (view === "heatmap") address = "/heatmap.jpg?";
  if (editing()) address = "/frame.jpg?clean=true&";
  // The time makes every address new, so the browser doesn't show a cached picture.
  $("picture").src = address + Date.now();
  $("show-live").setAttribute("aria-pressed", String(view === "live"));
  $("show-heatmap").setAttribute("aria-pressed", String(view === "heatmap"));
}
$("show-live").onclick = () => { view = "live"; showPicture(); };
$("show-heatmap").onclick = () => { view = "heatmap"; showPicture(); };
setInterval(() => { if (view === "heatmap" && !editing()) showPicture(); }, 2000);

// There is no picture until the model is loaded, so try again until there is one.
let retry;
$("picture").onload = () => { $("picture").hidden = false; };
$("picture").onerror = () => {
  $("picture").hidden = true; // hides the browser's icon for a broken picture
  clearTimeout(retry);
  retry = setTimeout(showPicture, 1500);
};

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/stats`);
  let layoutVersion = null; // goes up when lines or zones are saved, on any open page
  socket.onmessage = (message) => {
    const stats = JSON.parse(message.data);
    if (layoutVersion === null) showPicture(); // just connected, perhaps after a server restart
    if (layoutVersion !== stats.layout_version) {
      layoutVersion = stats.layout_version;
      loadLayout();
    }
    show(stats);
  };
  socket.onclose = () => {
    $("status").textContent = "Lost the connection. Trying again.";
    $("status").classList.add("bad");
    setTimeout(connect, 1500);
  };
}

async function loadLayout() {
  const before = JSON.stringify([layout?.lines, layout?.zones]);
  const answer = await fetch("/api/layout");
  layout = await answer.json();
  if (editing() && !saving && JSON.stringify([layout.lines, layout.zones]) !== before) {
    showProblem("The lines were changed in another window. If you save now, those changes are lost.");
  }
  const [width, height] = layout.frame;
  const picture = document.querySelector(".picture");
  picture.style.aspectRatio = `${width} / ${height}`;
  picture.style.maxWidth = `calc(82vh * ${width / height})`; // so that an upright video fits on the screen
  $("edit").hidden = layout.read_only || editing();
  $("saved-in").textContent = {
    sample: "Saving counts the clip again from the beginning. Changes to the sample are lost when you stop FlowCount.",
    video: `Saving writes ${layout.saved_in} and counts the video again from the beginning.`,
    camera: `Saving writes ${layout.saved_in}. Lines and zones that you don't move keep their count. Swapping in and out, or a new length, starts at zero.`,
  }[layout.mode];
}

let draft = null; // what is being edited: { frame, lines, zones }
let saving = false;
const editing = () => draft !== null;
const editor = $("editor");

function openEditor() {
  draft = { frame: layout.frame, lines: structuredClone(layout.lines), zones: structuredClone(layout.zones) };
  editor.setAttribute("viewBox", `0 0 ${layout.frame.join(" ")}`);
  setEditing(true);
  drawDraft();
}

function setEditing(on) {
  if (!on) draft = null;
  editor.toggleAttribute("hidden", !on); // SVG elements have no .hidden property
  $("layout").hidden = $("edit-hint").hidden = !on;
  $("edit").hidden = on;
  document.querySelector(".views").hidden = on;
  showProblem("");
  showPicture();
}

function showProblem(text) {
  $("layout-problem").textContent = text;
  $("layout-problem").hidden = !text;
  if (text) $("layout-problem").scrollIntoView({ block: "nearest" });
}

function drawDraft() {
  editor.replaceChildren();
  $("items").replaceChildren();
  for (const line of draft.lines) addToEditor("line", line, draft.lines);
  for (const zone of draft.zones) addToEditor("zone", zone, draft.zones);
}

function addToEditor(kind, item, group) {
  const redraw = drawShape(kind, item);
  $("items").append(settingsRow(kind, item, group, redraw));
}

// Draw a line or zone on the picture. Returns a function that updates it after a change.
function drawShape(kind, item) {
  const [width, height] = draft.frame;
  const px = width / (editor.clientWidth || width); // one screen pixel, in picture units
  const shape = svg("polygon", { class: `shape ${kind}` });
  const inArrow = svg("path", { class: "arrow", d: ARROW });
  const label = svg("text", { class: "tag", "font-size": 16 * px, "stroke-width": 4 * px, "text-anchor": "middle" });
  const inside = (value, most) => Math.round(Math.min(Math.max(value, 0), most));
  const handles = item.points.map((_, i) =>
    pointHandle(7 * px, () => item.points[i], (x, y) => {
      item.points[i] = [inside(x, width), inside(y, height)];
      redraw();
    }));

  function redraw() {
    shape.setAttribute("points", item.points.join(" "));
    handles.forEach((handle, i) => {
      handle.setAttribute("cx", item.points[i][0]);
      handle.setAttribute("cy", item.points[i][1]);
      handle.setAttribute("aria-label", `${item.name}, point ${i + 1}`);
    });
    label.textContent = item.name;
    const sum = (axis) => item.points.reduce((total, point) => total + point[axis], 0);
    const middle = [sum(0) / item.points.length, sum(1) / item.points.length];
    if (kind === "zone") {
      label.setAttribute("x", middle[0]);
      label.setAttribute("y", middle[1] + 5 * px);
    } else {
      const [x, y] = item.points[0];
      const onTheRight = x > width / 2;
      label.setAttribute("x", x + (onTheRight ? -12 : 12) * px);
      label.setAttribute("y", Math.max(y - 10 * px, 18 * px));
      label.setAttribute("text-anchor", onTheRight ? "end" : "start");
      // The arrow starts at the middle of the line.
      inArrow.setAttribute("transform", `translate(${middle.join(" ")}) rotate(${inwardAngle(item.points)}) scale(${px}) translate(-12 -24)`);
    }
  }

  editor.prepend(shape); // below everything else, or a zone would cover the handles of a line inside it
  if (kind === "line") editor.append(inArrow);
  editor.append(label, ...handles);
  redraw();
  return redraw;
}

// A white point that can be dragged. The arrow keys move it by 1% of the picture's width, or by
// one pixel together with Shift.
function pointHandle(radius, place, moveTo) {
  const handle = svg("circle", {
    class: "handle", r: radius, tabindex: 0, role: "button",
    onpointerdown: (event) => handle.setPointerCapture(event.pointerId),
    onpointermove: (event) => {
      if (!handle.hasPointerCapture(event.pointerId)) return;
      const at = new DOMPoint(event.clientX, event.clientY).matrixTransform(editor.getScreenCTM().inverse());
      moveTo(at.x, at.y);
    },
    onkeydown: (event) => {
      const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
      if (!direction) return;
      event.preventDefault();
      const step = event.shiftKey ? 1 : draft.frame[0] / 100;
      const [x, y] = place();
      moveTo(x + direction[0] * step, y + direction[1] * step);
    },
  });
  return handle;
}

// The settings of a line or zone, as a row in the list below the picture.
function settingsRow(kind, item, group, redraw) {
  const field = (text, input) => html("label", {}, text, input);
  // A button that changes the draft. Everything is drawn again, and the focus stays where it was.
  const button = (text, change, style = null) =>
    html("button", {
      type: "button", class: style,
      onclick: (event) => {
        const buttons = () => [...$("items").querySelectorAll("button")];
        const at = buttons().indexOf(event.currentTarget);
        change();
        drawDraft();
        (buttons()[at] ?? buttons().at(-1) ?? $("add-line")).focus();
      },
    }, text);
  const name = html("input", {
    value: item.name, maxlength: 100, required: "",
    oninput: () => { item.name = name.value; redraw(); },
  });
  const remove = button("Remove", () => group.splice(group.indexOf(item), 1), "quiet");

  if (kind === "line") {
    const expect = html(
      "select", { onchange: () => { item.expect = expect.value || null; } },
      html("option", { value: "" }, "Both ways"),
      html("option", { value: "in" }, "In only"),
      html("option", { value: "out" }, "Out only"),
    );
    expect.value = item.expect ?? "";
    return html(
      "li", {},
      field("Line name", name), field("Expected direction", expect),
      button("Swap in and out", () => item.points.reverse()), remove,
    );
  }
  const number = (setting, placeholder) => {
    const input = html("input", {
      type: "number", min: 0, max: 999999, step: "any", placeholder, value: item[setting] ?? "",
      oninput: () => { item[setting] = input.value ? Number(input.value) : null; },
    });
    return input;
  };
  return html(
    "li", {},
    field("Zone name", name), field("Meters along the road", number("length", "for speeds")),
    button("Add corner", () => addCorner(item.points)), remove,
    html(
      "fieldset", {}, html("legend", {}, "Seconds until an alert"),
      field("Any stay", number("dwell", "never")),
      field("Vehicle standing still", number("stalled", "never")),
      field("Person inside", number("intrusion", "never")),
      field("Thing on the road", number("debris", "never")),
    ),
  );
}

// Put a new corner in the middle of the zone's longest side.
function addCorner(points) {
  const next = (i) => points[(i + 1) % points.length];
  const length = (i) => Math.hypot(next(i)[0] - points[i][0], next(i)[1] - points[i][1]);
  let longest = 0;
  for (let i = 1; i < points.length; i += 1) {
    if (length(i) > length(longest)) longest = i;
  }
  const [x1, y1] = points[longest];
  const [x2, y2] = next(longest);
  points.splice(longest + 1, 0, [Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2)]);
}

function addItem(kind, points) {
  const group = draft[`${kind}s`];
  const taken = new Set(group.map((item) => item.name));
  let n = 1;
  while (taken.has(`${kind}${n}`)) n += 1;
  const [width, height] = draft.frame;
  const down = 0.1 * (group.length % 4); // so that it doesn't cover the one before
  group.push({
    name: `${kind}${n}`,
    points: points.map(([x, y]) => [Math.round(x * width), Math.round((y + down) * height)]),
  });
  drawDraft();
}

$("edit").onclick = openEditor;
$("cancel").onclick = () => { setEditing(false); $("edit").focus(); };
$("add-line").onclick = () => addItem("line", [[0.25, 0.5], [0.75, 0.5]]);
$("add-zone").onclick = () => addItem("zone", [[0.35, 0.35], [0.65, 0.35], [0.65, 0.65], [0.35, 0.65]]);

$("layout").onsubmit = async (event) => {
  event.preventDefault();
  saving = true;
  try {
    const answer = await fetch("/api/layout", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(draft),
    });
    if (!answer.ok) {
      const problem = await answer.json();
      return showProblem(`Not saved: ${problem.detail}`);
    }
  } catch {
    return showProblem("Not saved: the server can't be reached.");
  } finally {
    saving = false;
  }
  setEditing(false);
  await loadLayout();
  $("edit").focus();
};

connect();
