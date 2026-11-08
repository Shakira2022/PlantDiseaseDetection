/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      boxShadow: { soft: '0 20px 50px -20px rgb(20 83 45 / 0.28)' },
    },
  },
  plugins: [],
}
