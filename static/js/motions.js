(() => {
  // Each silent MP4 contains both 20 fps renders side by side, in the same frame.
  const transfers = [
    { id: "b2h", name: "BABEL → HumanML3D", examples: [
      { id: "c03", prompt: "a person in a fighting stance does two kicks with their right leg." },
      { id: "t08", prompt: "person leans forward goes onto knees whilst first putting left hand on ground for support and stays on knees" },
      { id: "t21", prompt: "a person hops forward with both legs and after a few hops they hop on top of something then back down right after." },
      { id: "c10", prompt: "a person loses their balance to the right, stumbles, and recovers." },
      { id: "c13", prompt: "a person steps to the left into a deep side lunge and then lunges right." },
      { id: "c02", prompt: "a person walks in a large circle." },
      { id: "t01", prompt: "a person jumping while rasing both hands, and move apart legs" },
      { id: "t04", prompt: "a person is walking backwards." },
      { id: "t09", prompt: "a person lightly kicks something with their right leg." },
    ] },
    { id: "b2m", name: "BABEL → MotionX", examples: [
      { id: "t13", prompt: "a person who is standing with his hands by his sides bends his knees and jumps in place, twice." },
      { id: "t12", prompt: "a man jumps from side to side with his hands to his torso." },
      { id: "t30", prompt: "a person jumps up and down several times." },
      { id: "t33", prompt: "A woman is sitting and touching her hands to her head at the same time." },
    ] },
    { id: "h2b", name: "HumanML3D → BABEL", examples: [
      { id: "x05", prompt: "walk in half a circle" },
      { id: "t62", prompt: "crouch" },
      { id: "x01", prompt: "walk up an incline or ramp" },
      { id: "x13", prompt: "jump jack" },
      { id: "x06", prompt: "swing arms" },
      { id: "x08", prompt: "stretch" },
      { id: "x02", prompt: "turn left" },
    ] },
    { id: "h2m", name: "HumanML3D → MotionX", examples: [
      { id: "x32", prompt: "the person slide right his left foot." },
      { id: "x35", prompt: "a woman performs a Maruta Aerial." },
      { id: "x24", prompt: "A person plays Zither." },
      { id: "x28", prompt: "A man and woman are walking, hugging." },
    ] },
    { id: "m2h", name: "MotionX → HumanML3D", examples: [
      { id: "m15", prompt: "a person is spinning and a circle and then kicks his red foot." },
      { id: "m16", prompt: "a person uses right arm to hit down to the left and then the left arm crosses over the right side of the body." },
      { id: "m19", prompt: "a standing person raises their hands to touch the back of the left wrist with the right hand and then lowers their hands again." },
      { id: "x57", reference: true, prompt: "from a standing position, the person slowly walks in a circle, counter-clockwise, and then stops" },
      { id: "x58", reference: true, prompt: "she jumps up and down, kicking her heels in the air." },
      { id: "x59", reference: true, prompt: "the person walked in a complete oval" },
      { id: "x60", reference: true, prompt: "a person hops on their left foot then their right" },
      { id: "x61", reference: true, prompt: "a man walkes slowly forward" },
      { id: "x63", reference: true, prompt: "a person bounces up and down on their toes with their arms bouncing along loosely by their sides." },
      { id: "x64", reference: true, prompt: "a person moves backwards then forwards then jumps." },
      { id: "x65", reference: true, prompt: "a person stands, waving back and forth with one arm." },
      { id: "x66", reference: true, prompt: "a man walks forward ,makes a u turn to the right side ,walks and then stops." },
      { id: "x67", reference: true, prompt: "a person walks to the right makes a u-turn clockwise and returns to the left of their initial position facing away" },
      { id: "x72", reference: true, prompt: "the person starts jumping jacks" },
    ] },
  ];

  const gallery = document.getElementById("motions");
  const find = selector => gallery.querySelector(selector);
  const tabs = find(".motion-transfers");
  const select = find(".motion-select");
  const dots = find(".motion-dots");
  const player = find(".motion-player");
  const video = find("video");
  const [left, right] = find(".motion-labels").children;
  const originalLabels = [left.textContent, right.textContent, video.getAttribute("aria-label")];
  const referenceLabels = ["MotionX zero-shot", right.textContent,
    "StableMoFusion with MotionX zero-shot on the left and After DOPO on the right. The original video labels the right panel “HumanML3D Ref. Swap”."];
  const poster = video.poster;
  const previous = find(".motion-prev");
  const next = find(".motion-next");
  const play = find(".motion-play");
  const seek = find("input");
  const clock = find(".motion-clock");
  const rate = find(".motion-rate");
  const full = find(".motion-full");
  const error = find(".motion-error");
  let group = -1;
  let index = 0;
  let visible = false;
  let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function button(label, action) {
    const node = document.createElement("button");
    node.type = "button";
    node.setAttribute("aria-label", label);
    node.addEventListener("click", action);
    return node;
  }

  transfers.forEach(({ name }, i) => {
    const tab = button(name, () => show(i, 0));
    tab.textContent = name;
    tabs.append(tab);
    select.add(new Option(name, i));
  });
  select.onchange = () => show(select.selectedIndex, 0);

  function updatePlayback() {
    if (!playing || !visible || document.hidden) {
      video.pause();
      return;
    }
    video.play().catch(reason => {
      // Changing slides can interrupt a pending play. A blocked autoplay
      // leaves the play button available for an explicit user gesture.
      if (reason.name === "NotAllowedError") playing = false;
    });
  }

  function show(groupIndex, exampleIndex, link = true) {
    const transfer = transfers[groupIndex];
    const example = transfer.examples[exampleIndex];
    if (group !== groupIndex) {
      group = groupIndex;
      [...tabs.children].forEach((tab, i) => tab.setAttribute("aria-pressed", i === group));
      select.selectedIndex = group;
      dots.replaceChildren(...transfer.examples.map(({ prompt }, i) => {
        const dot = button("Example " + (i + 1) + ". " + prompt, () => show(groupIndex, i));
        dot.title = prompt;
        return dot;
      }));
    }
    index = exampleIndex;
    const count = (index + 1) + " / " + transfer.examples.length;
    [...dots.children].forEach((dot, i) => dot.setAttribute("aria-pressed", i === index));
    find(".motion-count").textContent = count;
    find("#motion-position").textContent = transfer.name + ", example " + count + ". ";
    find("#motion-text").textContent = example.prompt;
    const [before, after, description] = example.reference ? referenceLabels : originalLabels;
    left.textContent = before;
    right.textContent = after;
    video.setAttribute("aria-label", description);
    if (example.reference) video.removeAttribute("title");
    else video.title = description;
    if (link) history.replaceState(null, "", "#motions-" + example.id);
    const src = "./static/videos/transfers/" + transfer.id + "/" + example.id + ".mp4";
    if (video.getAttribute("src") === src) return;
    error.hidden = true;
    video.poster = group === 0 && index === 0 ? poster : "";
    video.preload = "auto";
    video.src = src;
    video.load();
    video.playbackRate = video.defaultPlaybackRate;
    updatePlayback();
  }

  function step(direction) {
    const n = transfers.length;
    let g = group, i = index + direction;
    if (i < 0) {
      g = (g + n - 1) % n;
      i = transfers[g].examples.length - 1;
    } else if (i === transfers[g].examples.length) {
      g = (g + 1) % n;
      i = 0;
    }
    show(g, i);
  }

  previous.onclick = () => step(-1);
  next.onclick = () => step(1);
  gallery.addEventListener("keydown", event => {
    if (event.target === seek || event.target === select || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const dotFocused = dots.contains(event.target);
      step(event.key === "ArrowRight" ? 1 : -1);
      if (dotFocused) dots.children[index].focus({ preventScroll: true });
    }
  });

  // Preserve vertical page scrolling and ignore taps when detecting swipes.
  let start;
  video.addEventListener("touchstart", event => {
    start = event.touches.length === 1 ? event.touches[0] : null;
  }, { passive: true });
  video.addEventListener("touchend", event => {
    if (!start) return;
    const dx = event.changedTouches[0].clientX - start.clientX;
    const dy = event.changedTouches[0].clientY - start.clientY;
    if (Math.abs(dx) > Math.max(40, Math.abs(dy) * 1.5)) {
      event.preventDefault();
      step(dx < 0 ? 1 : -1);
    }
    start = null;
  }, { passive: false });

  play.onclick = video.onclick = () => {
    playing = video.paused;
    updatePlayback();
  };
  video.onplay = video.onpause = () => {
    play.setAttribute("aria-label", play.title = video.paused ? "Play" : "Pause");
    play.classList.toggle("is-playing", !video.paused);
  };
  rate.onclick = () => {
    const slow = video.defaultPlaybackRate === 1;
    video.defaultPlaybackRate = video.playbackRate = slow ? 0.5 : 1;
    rate.setAttribute("aria-pressed", slow);
    rate.textContent = slow ? "0.5×" : "1×";
  };
  video.ontimeupdate = video.onloadedmetadata = video.onemptied = () => {
    const duration = video.duration || 0;
    seek.max = duration;
    seek.value = video.currentTime;
    seek.style.setProperty("--progress", (duration ? video.currentTime / duration * 100 : 0) + "%");
    seek.setAttribute("aria-valuetext", video.currentTime.toFixed(2) + " seconds");
    clock.textContent = video.currentTime.toFixed(2) + " / " + duration.toFixed(2) + " s";
  };
  seek.oninput = () => {
    if (video.readyState) video.currentTime = seek.valueAsNumber;
  };
  video.onerror = () => { error.hidden = false; };
  error.querySelector("button").onclick = () => {
    error.hidden = true;
    video.load();
    updatePlayback();
  };

  if (document.fullscreenEnabled) {
    full.hidden = false;
    full.onclick = () => document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen();
    document.addEventListener("fullscreenchange", () => {
      full.setAttribute("aria-label", full.title = document.fullscreenElement ? "Exit full screen" : "Full screen");
    });
  } else if (video.webkitEnterFullscreen) {
    full.hidden = false;
    full.onclick = () => video.webkitEnterFullscreen();
  }

  function openLink() {
    const id = location.hash.replace(/^#motions-/, "");
    for (const [g, transfer] of transfers.entries()) {
      const i = transfer.examples.findIndex(example => example.id === id);
      if (i < 0) continue;
      show(g, i, false);
      gallery.scrollIntoView({ block: "center" });
      return;
    }
  }

  video.controls = false;
  video.muted = true;
  for (const node of [previous, next, select, find(".motion-pagination"), find(".motion-controls")]) node.hidden = false;
  show(0, 0, false);
  openLink();
  window.addEventListener("hashchange", openLink);
  document.addEventListener("visibilitychange", updatePlayback);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible && video.preload === "none") video.preload = "auto";
    updatePlayback();
  }).observe(player);
})();
