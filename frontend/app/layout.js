import "./globals.css";
import Background from "../components/Background";

export const metadata = {
  title: "StyleLens AI — AI outfit detection & styling advice",
  description: "Upload an outfit photo. StyleLens detects garments, measures colours and writes personalised styling advice.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <Background />
        {children}
      </body>
    </html>
  );
}
