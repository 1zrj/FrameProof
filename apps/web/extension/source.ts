/** Auto-fill only recognized video pages. Other public links require an explicit paste. */
export function videoSource(raw: string, manual = false): string | null {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    return null;
  }
  if (!["https:", "http:"].includes(url.protocol) || url.username || url.password || url.href.length > 2000) return null;
  url.hash = "";
  const { hostname, pathname, searchParams } = url;
  if (["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"].includes(hostname)) {
    const id = hostname === "youtu.be" ? pathname.slice(1).split("/")[0]
      : pathname === "/watch" ? searchParams.get("v")
      : pathname.match(/^\/(?:shorts|live|embed)\/([^/]+)/)?.[1];
    if (id && /^[\w-]{11}$/.test(id)) return "https://www.youtube.com/watch?v=" + id;
  }
  if (["bilibili.com", "www.bilibili.com", "m.bilibili.com"].includes(hostname)) {
    const id = pathname.match(/^\/video\/(BV[a-zA-Z0-9]+|av\d+)\/?$/)?.[1];
    const page = searchParams.get("p");
    if (id) return "https://www.bilibili.com/video/" + id +
      (page && /^[1-9]\d*$/.test(page) && page !== "1" ? "?p=" + page : "");
  }
  if (manual || (!url.search && /\.(mp4|webm|mov|m4v)$/i.test(pathname))) return url.href;
  return null;
}

export async function activeVideo() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab?.url ? videoSource(tab.url) : null;
}

export async function seekSource(source: string, seconds: number) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const expected = videoSource(source, true);
  if (!expected || !tab?.url || tab.id == null || videoSource(tab.url, true) !== expected) {
    throw new Error("请切回导入时的视频页，并在该页点击一次 FrameProof 扩展图标。");
  }
  const [frame] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    args: [tab.url, seconds] as [string, number],
    func: (expectedUrl, time) => {
      if (location.href !== expectedUrl) return false;
      const area = (v: HTMLVideoElement) => v.clientWidth * v.clientHeight;
      const video = Array.from(document.querySelectorAll("video"))
        .filter((v) => area(v) > 0 && v.readyState >= 1)
        .sort((a, b) => area(b) - area(a))[0];
      if (!video || time > video.duration) return false;
      video.currentTime = time;
      return true;
    },
  });
  if (!frame?.result) throw new Error("未找到可定位的播放器，请先在原网页播放视频。");
}
