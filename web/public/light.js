// Loaded before first paint, so the page never flashes in the wrong light.
// A file and not an inline script, because the security policy forbids those.
// The browser bar takes the colour of the paper: style.css --paper of each light.
window.applyLight = (light) => {
  document.documentElement.dataset.light = light;
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', light === 'uv' ? '#1e1452' : '#dfe9e3');
};
window.applyLight(localStorage.getItem('light') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'uv' : 'day'));
