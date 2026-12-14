import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FrameProof — Evidence-Grounded Video Agent",
  description:
    "Upload videos, run evidence-verified AI analysis, and jump straight to every timestamped proof.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN" className="dark">
      <body className="bg-bg text-text antialiased selection:bg-accent selection:text-on-accent">
        {children}
      </body>
    </html>
  );
}
