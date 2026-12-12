// Loaded before first paint, so the page never flashes in the wrong light.
// A file and not an inline script, because the security policy forbids those.
document.documentElement.dataset.light =
  localStorage.getItem('light') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'uv' : 'day');
