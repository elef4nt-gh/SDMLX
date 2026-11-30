// Canvas equivalent of a CSS ellipsis at the start of a filename.
export function fitWidgetText(ctx, text, width, keepEnd = true) {
  if (ctx.measureText(text).width <= width) return text;
  const ellipsis = "…";
  if (ctx.measureText(ellipsis).width > width) return "";
  const chars = Array.from(text);
  const candidate = count => keepEnd
    ? ellipsis + chars.slice(chars.length - count).join("")
    : chars.slice(0, count).join("") + ellipsis;
  let lo = 0, hi = chars.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(candidate(mid)).width <= width) lo = mid;
    else hi = mid - 1;
  }
  return candidate(lo);
}
