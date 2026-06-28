const defaultTheme = require('tailwindcss/defaultTheme');
const scrollbar = require('tailwind-scrollbar');

module.exports = {
  darkMode: 'class',
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        'modern-dark-primary': '#202123',
        'modern-dark-secondary': '#202123',
        'modern-dark-tertiary': '#444654',
        'modern-dark-accent': '#10a37f',
        'modern-dark-accent-hover': '#0e8a6f',
        'modern-dark-border': '#52545e',
        'modern-dark-text-primary': '#d9dadc',
        'modern-dark-text-secondary': '#71757a',
        'modern-dark-user-message': '#19c37d',
        'modern-dark-header-input': '#2a2b32',
      },
      fontFamily: {
        sans: ['Inter', ...defaultTheme.fontFamily.sans],
      },
    },
  },
  plugins: [
    scrollbar,
  ],
}
