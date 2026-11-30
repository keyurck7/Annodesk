import {
  createIcons, ArrowRight, Camera, Check, ChevronDown, ChevronLeft, ChevronRight,
  CircleCheck, Download, Film, FlaskConical, Folder, Hand, Image, Images, Keyboard,
  Layers, ListFilter, Maximize, Minus, MousePointer2, Pencil, Plus, Save, ScanLine,
  Settings2, Sparkles, SquareDashed, Tag, Trash2, Undo2, WandSparkles, X, Play, Pause, Volume2, VolumeX,
} from "lucide";
import { computePosition, flip, offset, shift } from "@floating-ui/dom";
import "./interface.css";

createIcons({
  nameAttr: "data-icon",
  attrs: { "aria-hidden": "true", focusable: "false" },
  icons: {
    ArrowRight, Camera, Check, ChevronDown, ChevronLeft, ChevronRight, CircleCheck,
    Download, Film, FlaskConical, Folder, Hand, Image, Images, Keyboard, Layers,
    ListFilter, Maximize, Minus, MousePointer2, Pencil, Plus, Save, ScanLine,
    Settings2, Sparkles, SquareDashed, Tag, Trash2, Undo2, WandSparkles, X, Play, Pause, Volume2, VolumeX,
  },
});

const tooltip = document.getElementById("toolTip");
let current = null;

function hide() {
  tooltip.hidden = true;
  current?.removeAttribute("aria-describedby");
  current = null;
}

async function show(target) {
  if (!target || target.disabled || target === current) return;
  hide();
  current = target;
  tooltip.textContent = target.dataset.tip;
  tooltip.hidden = false;
  target.setAttribute("aria-describedby", tooltip.id);
  const { x, y } = await computePosition(target, tooltip, {
    strategy: "fixed",
    placement: target.dataset.placement || "bottom",
    middleware: [offset(8), flip(), shift({ padding: 8 })],
  });
  if (target === current) Object.assign(tooltip.style, { left: x + "px", top: y + "px" });
}

for (const button of document.querySelectorAll("[data-tip]")) {
  button.addEventListener("pointerenter", (event) => {
    if (event.pointerType !== "touch") show(button);
  });
  button.addEventListener("pointerleave", hide);
  button.addEventListener("focus", () => show(button));
  button.addEventListener("blur", hide);
  button.addEventListener("click", hide);
}
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") hide();
});
window.addEventListener("resize", hide);
