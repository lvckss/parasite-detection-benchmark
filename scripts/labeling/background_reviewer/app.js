const $ = (id) => document.getElementById(id)
const state = { images: [], categories: new Map(), reviews: {}, current: null, saving: false }
const names = { pending: 'Pendiente', accepted: 'Válido', rejected: 'Descartado' }
const decision = (id) => state.reviews[id] || 'pending'

function filteredImages() {
  const query = $('search').value.trim().toLowerCase()
  return state.images.filter((image) => ($('filter').value === 'all' || decision(image.id) === $('filter').value)
    && ($('category').value === 'all' || image.objects.some((object) => String(object.category_id) === $('category').value))
    && (!query || image.id.includes(query) || image.file_name.toLowerCase().includes(query)))
}

function render() {
  const images = filteredImages()
  if (!images.some((image) => image.id === state.current)) state.current = images[0]?.id ?? null
  const counts = { accepted: 0, rejected: 0, pending: 0 }
  state.images.forEach((image) => counts[decision(image.id)]++)
  $('summary').textContent = `${state.images.length} fondos · ${counts.accepted} válidos · ${counts.rejected} descartados · ${counts.pending} pendientes`
  $('visibleCount').textContent = `${images.length} fondos en el filtro`
  const fragment = document.createDocumentFragment()
  images.forEach((image) => {
    const button = document.createElement('button')
    button.className = `candidate${image.id === state.current ? ' current' : ''}`
    button.setAttribute('aria-pressed', String(image.id === state.current))
    const id = document.createElement('b')
    id.textContent = `#${image.id}`
    const status = document.createElement('span')
    status.textContent = names[decision(image.id)]
    const category = document.createElement('small')
    category.textContent = [...new Set(image.objects.map((object) => state.categories.get(object.category_id)))].join(', ')
    button.append(id, status, category)
    button.addEventListener('click', () => {
      if (state.saving) return
      state.current = image.id
      render()
    })
    fragment.append(button)
  })
  $('candidates').replaceChildren(fragment)
  renderImage(images)
}

function renderImage(images) {
  const index = images.findIndex((image) => image.id === state.current)
  const image = images[index]
  $('imageTitle').textContent = image ? `Fondo #${image.id} · ${[...new Set(image.objects.map((object) => state.categories.get(object.category_id)))].join(', ')}` : 'No hay fondos en este filtro'
  $('position').textContent = image ? `${index + 1} / ${images.length}` : ''
  $('imageDetails').textContent = image
    ? `${image.objects.length} objetos anotados eliminados · ${(100 * image.mask_pixels / (image.width * image.height)).toFixed(1)} % reconstruido · ${image.width} × ${image.height} px · ${names[decision(image.id)]}` : ''
  for (const [id, value] of [['accept', 'accepted'], ['reject', 'rejected'], ['reset', 'pending']]) {
    $(id).disabled = state.saving || !image
    $(id).setAttribute('aria-pressed', String(Boolean(image && decision(image.id) === value)))
  }
  $('previous').disabled = state.saving || index <= 0
  $('next').disabled = state.saving || index < 0 || index >= images.length - 1
  for (const [id, route] of [['originalImage', 'original'], ['cleanImage', 'clean']]) {
    $(id).hidden = !image
    if (image) $(id).src = `/${route}/${encodeURIComponent(image.id)}`
    else $(id).removeAttribute('src')
  }
  $('maskImage').hidden = !image || !$('showMask').checked
  if (image) $('maskImage').src = `/mask/${encodeURIComponent(image.id)}`
  else $('maskImage').removeAttribute('src')
  for (const [id, route] of [['originalLink', 'original'], ['cleanLink', 'clean']]) {
    if (image) $(id).href = `/${route}/${encodeURIComponent(image.id)}`
    else $(id).removeAttribute('href')
  }
}

function scrollToCurrent() {
  $('candidates').querySelector('.current')?.scrollIntoView({ block: 'nearest' })
}

function move(offset) {
  if (state.saving) return
  const images = filteredImages()
  const index = images.findIndex((image) => image.id === state.current)
  if (images[index + offset]) {
    state.current = images[index + offset].id
    render()
    scrollToCurrent()
  }
}

async function review(value) {
  if (state.saving || !state.current) return
  const id = state.current
  const images = filteredImages()
  const index = images.findIndex((image) => image.id === id)
  state.saving = true
  $('saveStatus').textContent = 'Guardando…'
  $('error').hidden = true
  renderImage(images)
  try {
    const response = await fetch('/api/review', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id, decision: value }),
    })
    if (!response.ok) throw new Error('No se pudo guardar la decisión')
    if (value === null) delete state.reviews[id]
    else state.reviews[id] = value
    state.current = images[index + 1]?.id ?? id
    $('saveStatus').textContent = 'Guardado'
  } catch (error) {
    $('saveStatus').textContent = 'Error al guardar'
    $('error').textContent = `${error.message} · Vuelve a intentarlo`
    $('error').hidden = false
  } finally {
    state.saving = false
    render()
    scrollToCurrent()
  }
}

$('accept').addEventListener('click', () => review('accepted'))
$('reject').addEventListener('click', () => review('rejected'))
$('reset').addEventListener('click', () => review(null))
$('previous').addEventListener('click', () => move(-1))
$('next').addEventListener('click', () => move(1))
for (const id of ['filter', 'category', 'search']) {
  $(id).addEventListener('input', () => { if (!state.saving) render() })
}
$('showMask').addEventListener('change', () => { $('maskImage').hidden = !state.current || !$('showMask').checked })
document.addEventListener('keydown', (event) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)
      || event.ctrlKey || event.metaKey || event.altKey || event.repeat) return
  const actions = { '1': () => review('accepted'), '2': () => review('rejected'), '3': () => review(null), ArrowLeft: () => move(-1), ArrowRight: () => move(1) }
  if (actions[event.key]) {
    event.preventDefault()
    actions[event.key]()
  }
})
for (const id of ['originalImage', 'cleanImage', 'maskImage']) {
  $(id).addEventListener('error', () => {
    if (!$(id).hasAttribute('src')) return
    $('error').textContent = 'No se pudo cargar una imagen del fondo actual'
    $('error').hidden = false
  })
}

async function init() {
  const response = await fetch('/api/candidates')
  if (!response.ok) throw new Error('No se pudieron cargar los fondos')
  const data = await response.json()
  state.images = data.images
  state.reviews = data.reviews
  data.categories.forEach((category) => {
    state.categories.set(category.id, category.name)
    const option = document.createElement('option')
    option.value = category.id
    option.textContent = `${category.name} · ${state.images.filter((image) => image.objects.some((object) => object.category_id === category.id)).length}`
    $('category').append(option)
  })
  render()
}
init().catch((error) => {
  $('summary').textContent = 'No se pudieron cargar los fondos'
  $('error').textContent = error.message
  $('error').hidden = false
})
