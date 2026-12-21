// A short message at the bottom of the screen, for a failure that has no place
// of its own on the page. Styled by .toast in index.css.
export function showToast(text) {
  const el = document.createElement('div')
  el.setAttribute('role', 'alert')
  el.className = 'toast'
  el.textContent = text
  document.body.appendChild(el)
  setTimeout(() => el.remove(), 5000)
}
