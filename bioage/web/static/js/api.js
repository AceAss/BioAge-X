export class ApiError extends Error {
  constructor(status, code, message) { super(message); this.status = status; this.code = code; }
}

export async function api(path, { method = "GET", body, form, signal } = {}) {
  const opts = { method, headers: {}, signal };
  if (form) opts.body = form;
  else if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  let res;
  try { res = await fetch("/api" + path, opts); }
  catch (e) { if (e.name === "AbortError") throw e; throw new ApiError(0, "network", "Could not reach the BioAge-X server. Is it still running?"); }
  const text = await res.text();
  let data = null;
  if (text) { try { data = JSON.parse(text); } catch (e) { /* not JSON */ } }
  if (!res.ok) throw new ApiError(res.status, data?.error?.code || "error", data?.error?.message || `The request failed (${res.status}).`);
  return data;
}

// Calls fn every `ms` until it returns true or the returned stop() is called. Errors stop the loop and are passed on.
export function poll(fn, ms, onError) {
  let stopped = false, timer = null;
  const tick = async () => {
    if (stopped) return;
    try { if (await fn()) return; } catch (e) { if (!stopped && onError) onError(e); return; }
    if (!stopped) timer = setTimeout(tick, ms);
  };
  timer = setTimeout(tick, 0);
  return () => { stopped = true; clearTimeout(timer); };
}
