import assert from "node:assert/strict";
import test from "node:test";
import { seekSource, videoSource } from "../extension/source.ts";

test("YouTube variants share a video ID without a playlist or tracking parameters", () => {
  const expected = "https://www.youtube.com/watch?v=0123_xyz-89";
  for (const url of [
    expected + "&list=other&t=30",
    "https://youtu.be/0123_xyz-89?si=tracking",
    "https://m.youtube.com/shorts/0123_xyz-89#test",
  ]) assert.equal(videoSource(url), expected);
  assert.equal(videoSource("https://www.youtube.com/"), null);
  assert.equal(videoSource("https://youtube.com.example/watch?v=0123_xyz-89"), null);
});

test("Bilibili preserves the selected part and drops tracking parameters", () => {
  const expected = "https://www.bilibili.com/video/BV1abcdefghi";
  assert.equal(videoSource(expected + "/?p=1"), expected);
  assert.equal(videoSource(expected + "/?spm_id_from=123&p=2&t=120"), expected + "?p=2");
  assert.equal(videoSource("https://m.bilibili.com/video/av123"), "https://www.bilibili.com/video/av123");
});

test("manual URLs allow query strings, reject credentials and non-HTTP schemes", () => {
  const direct = "https://example.org/video.mp4";
  assert.equal(videoSource(direct + "#t=15"), direct);
  assert.equal(videoSource(direct + "?key=secret"), null);
  assert.equal(videoSource(direct + "?key=secret", true), direct + "?key=secret");
  for (const value of ["chrome://settings", "file:///demo.mp4", "javascript:alert(1)",
    "https://user:pass@example.org/video.mp4", "https://example.org/" + "x".repeat(2000)]) {
    assert.equal(videoSource(value, true), null);
  }
});

test("seek only injects into the original video and part", async () => {
  const source = "https://www.bilibili.com/video/BV1abcdefghi?p=2";
  const tab = { id: 3, url: source + "&t=10" };
  const calls: unknown[] = [];
  Object.defineProperty(globalThis, "chrome", {
    configurable: true,
    value: {
      tabs: { query: async () => [tab] },
      scripting: { executeScript: async ({ args }: { args: unknown[] }) => {
        calls.push(args);
        return [{ result: true }];
      } },
    },
  });
  try {
    await assert.rejects(seekSource(source.replace("p=2", "p=3"), 5), /切回/);
    await assert.rejects(seekSource("", 5), /切回/);
    await seekSource(source, 17);
    assert.deepEqual(calls, [[tab.url, 17]]);
  } finally {
    Reflect.deleteProperty(globalThis, "chrome");
  }
});
