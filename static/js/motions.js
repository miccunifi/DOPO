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
      { id: "c01_b2h_raises_both", hideTooltip: true, prompt: "a person raises both hands and pushes outward, then return hands to a downward starting position. the person the puts both hands on hips, and return them to sides one more time before slightly crossing both arms." },
    ] },
    { id: "b2m", name: "BABEL → MotionX", examples: [
      { id: "t13", prompt: "a person who is standing with his hands by his sides bends his knees and jumps in place, twice." },
      { id: "t12", prompt: "a man jumps from side to side with his hands to his torso." },
      { id: "t30", prompt: "a person jumps up and down several times." },
      { id: "t33", prompt: "A woman is sitting and touching her hands to her head at the same time." },
      { id: "c04_b2m_walks_bends", hideTooltip: true, prompt: "a person walks forward and bends down and grabs his right knee in pain. he attempts to straighten up and walk forward and then bends down to grab his knee again. he then walks backward to his right." },
      { id: "c05_b2m_bends_at", hideTooltip: true, prompt: "a person bends down at the waist and picks up something from the floor with both hands and places the object to the right side, then turns to the left side and grabs something waist high with both hands." },
      { id: "c07_b2m_has_both", hideTooltip: true, prompt: "man has both hands on his hips, flares elbows outward and looks right. he drops both hands down at his sides and he waves hi several times with his left hand. he brings his left hand up to his mouth as if sneezing or coughing." },
      { id: "c08_b2m_begins_stan", hideTooltip: true, prompt: "a man begins in a standing position. he reaches out with his right hand to grasp something nearby at waist height. he then steps forward a few steps and extends his right hand out. he ends by returning his right hand to his side." },
      { id: "c10_b2m_steps_leave", hideTooltip: true, prompt: "a person steps forward, leave over and picks something up with his right hand and something with his left hand, then uses what is in his right hand to caress what is in his left hand before returning both items to their original places." },
      { id: "c12_b2m_leans_right", hideTooltip: true, prompt: "person leans down to the right and reaches out with his left arm as if grabbing something, then turns to the right and makes another grabbing motion, then makes a buffing motion with his left arm as if cleaning off something he picked up, and then leaning down once more with his left arm." },
    ] },
    { id: "h2b", name: "HumanML3D → BABEL", examples: [
      { id: "x05", prompt: "walk in half a circle" },
      { id: "t62", prompt: "crouch" },
      { id: "x01", prompt: "walk up an incline or ramp" },
      { id: "x13", prompt: "jump jack" },
      { id: "x06", prompt: "swing arms" },
      { id: "x08", prompt: "stretch" },
      { id: "x02", prompt: "turn left" },
      { id: "c23_h2b_roll_upper", hideTooltip: true, prompt: "roll upper body in circular motion from waist" },
      { id: "c25_h2b_make_large", hideTooltip: true, prompt: "make large counter clockwise circles with left leg in front of body" },
      { id: "c27_h2b_stretch_leg", hideTooltip: true, prompt: "stretch his legs up and walk" },
    ] },
    { id: "h2m", name: "HumanML3D → MotionX", examples: [
      { id: "x32", prompt: "the person slide right his left foot." },
      { id: "x35", prompt: "a woman performs a Maruta Aerial." },
      { id: "x24", prompt: "A person plays Zither." },
      { id: "x28", prompt: "A man and woman are walking, hugging." },
      { id: "c13_h2m_figure_lift", hideTooltip: true, prompt: "figure lifts right foot up to left inner thigh, then spreads arms out wide, holding this postion momentarily. figure then drops arms and right leg, proceeding to move to the right and spread legs wide." },
      { id: "c15_h2m_peraon_walk", hideTooltip: true, prompt: "a peraon walks forward, bows slightly, and waves with their left hand.the person then turns slightly to the left while continuing to wave and moves foward while waving." },
      { id: "c17_h2m_appearing_b", hideTooltip: true, prompt: "a woman, appearing to be doing yoga, bends backward and makes a bridge with her body. she then lifts her right leg up straight and plants back down and stands back upright." },
      { id: "c18_h2m_oerson_face", hideTooltip: true, prompt: "a oerson faces front, swing arms to the right twice, turns to the back and swings arms to the left, turns to the front and swinfs arms to the right, as if playing tennis" },
      { id: "c20_h2m_waves_left", hideTooltip: true, prompt: "a person waves their left hand, sways from back and forth, then waves around their right hand, then puts both hands on their hips and shifts their weight onto their left side" },
      { id: "c22_h2m_raises_one", hideTooltip: true, prompt: "a person raises one arm and waves it length-wise behind their back and then in front, then brings both arms perpendicular to the body, fists near shoulders." },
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
    { id: "m2b", name: "MotionX → BABEL", examples: [
      { id: "c30_m2b_style_hair", hideTooltip: true, prompt: "style hair with right hand" },
      { id: "c32_m2b_roll_right", hideTooltip: true, prompt: "roll right ankle in front of body clockwise" },
      { id: "c33_m2b_punching_le", hideTooltip: true, prompt: "punching left to the top" },
      { id: "c34_m2b_hop_side", hideTooltip: true, prompt: "hop side to side with hands in front of groin" },
      { id: "c35_m2b_punching_ri", hideTooltip: true, prompt: "punching right to the top" },
      { id: "c36_m2b_move_left", hideTooltip: true, prompt: "move left arm in circles" },
      { id: "c37_m2b_right_hand", hideTooltip: true, prompt: "right hand wave gesture series" },
      { id: "c38_m2b_rotate_wais", hideTooltip: true, prompt: "rotate waist in circular motion" },
      { id: "c39_m2b_windmill_bo", hideTooltip: true, prompt: "windmill both arms from shoulder" },
      { id: "c40_m2b_move_right", hideTooltip: true, prompt: "move right arm in circles" },
    ] },
  ];

  const gallery = document.getElementById("motions");
  const find = selector => gallery.querySelector(selector);
  const tabs = find(".motion-transfers");
  const select = find(".motion-select");
  const dots = find(".motion-dots");
  const player = find(".motion-player");
  const video = find("video");
  const left = find(".motion-labels span");
  const originalLeft = left.textContent;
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
    left.textContent = example.reference ? "MotionX zero-shot" : originalLeft;
    if (example.reference || example.hideTooltip) video.removeAttribute("title");
    else video.title = "Pretrained model on the left and DOPO on the right";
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
