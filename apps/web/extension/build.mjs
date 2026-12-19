import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { build } from "esbuild";
import postcss from "postcss";
import tailwind from "@tailwindcss/postcss";

const outdir = "dist/chrome";
await mkdir(outdir, { recursive: true });
await build({
  entryPoints: ["extension/panel.tsx", "extension/worker.ts"],
  outdir,
  bundle: true,
  minify: true,
  jsx: "automatic",
  target: "chrome116",
  define: {
    "process.env.NODE_ENV": '"production"',
    FRAMEPROOF_EXTENSION_API: '"http://127.0.0.1:8000"',
  },
});

const from = "src/app/globals.css";
const css = await readFile(from, "utf8");
const result = await postcss([tailwind({ optimize: true })]).process(css, { from });
await writeFile(outdir + "/panel.css", result.css);
const manifest = JSON.parse(await readFile("extension/manifest.json", "utf8"));
for (const file of ["manifest.json", "panel.html", ...Object.values(manifest.icons)]) {
  await copyFile("extension/" + file, outdir + "/" + file);
}
console.log("Chrome extension built in " + outdir);
