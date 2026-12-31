import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Local_RL Cloud Studio — On-Device SLM Inference & RL Telemetry",
  description:
    "Zero-cost Grafana-style hardware telemetry, interactive PagedAttention + RadixAttention simulator, GPU/SLM budgeter, and MongoDB-backed GRPO/RL run viewer.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
