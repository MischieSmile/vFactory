/** @type {import('next').NextConfig} */
const nextConfig = {
  images: {
    remotePatterns: [
      {
        protocol: "http",
        hostname: "localhost",
        port: "7860",
        pathname: "/static/**",
      },
    ],
  },
};

export default nextConfig;
