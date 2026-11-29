const $ = (id) => document.getElementById(id)
const state = { images: [], reviews: {}, current: null, saving: false }
const names = { pending: 'Pendiente', accepted: 'Válida', rejected: 'Descartada' }
const percent = (fraction) => `${(fraction * 100).toLocaleString('es', { maximumFractionDigits: 1 })} %`
const decision = (id) => state.reviews[id] || 'pending'

function filteredImages() {
  const minimum = Number($('minimum').value) / 100
  const query = $('search').value.trim().toLowerCase()
  return state.images.filter((image) => image.free_fraction >= minimum
    && image.id.toLowerCase().includes(query)
    && ($('filter').value === 'all' || decision(image.id) === $('filter').value))
}

function render() {
  const images = filteredImages()
  if (!images.some((image) => image.id === state.current)) state.current = images[0]?.id ?? null
  const counts = { accepted: 0, rejected: 0, pending: 0 }
  state.images.forEach((image) => counts[decision(image.id)]++)
  $('summary').textContent = `${state.images.length} candidatas · ${counts.accepted} válidas · ${counts.rejected} descartadas · ${counts.pending} pendientes`
  $('visibleCount').textContent = `${images.length} candidatas en el filtro`
  $('minimumValue').textContent = `${$('minimum').value} %`
  const fragment = document.createDocumentFragment()
  images.forEach((image) => {
    const button = document.createElement('button')
    button.className = `candidate${image.id === state.current ? ' current' : ''}`
    button.setAttribute('aria-pressed', String(image.id === state.current))
    const id = document.createElement('b')
    id.textContent = image.id
    const free = document.createElement('span')
    free.textContent = percent(image.free_fraction)
    const status = document.createElement('small')
    status.textContent = `${names[decision(image.id)]} · ${image.boxes.length} objetos`
    button.append(id, free, status)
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

function svgElement(name, attributes) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name)
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value))
  return element
}

function renderImage(images) {
  const index = images.findIndex((image) => image.id === state.current)
  const image = images[index]
  $('imageStage').replaceChildren()
  $('imageTitle').textContent = image ? `Imagen ${image.id}` : 'No hay candidatas en este filtro'
  $('position').textContent = image ? `${index + 1} / ${images.length}` : ''
  $('imageDetails').textContent = image
    ? `${percent(image.free_fraction)} libre de cajas · ${image.boxes.length} objetos · ${image.width} × ${image.height} · ${names[decision(image.id)]}` : ''
  $('previous').disabled = state.saving || index <= 0
  $('next').disabled = state.saving || index < 0 || index >= images.length - 1
  for (const [id, value] of [['accept', 'accepted'], ['reject', 'rejected'], ['reset', 'pending']]) {
    $(id).disabled = state.saving || !image
    $(id).setAttribute('aria-pressed', String(Boolean(image && decision(image.id) === value)))
  }
  if (!image) return
  // compartimos coordenadas entre la imagen y sus cajas para mantener la alineación
  const svg = svgElement('svg', { viewBox: `0 0 ${image.width} ${image.height}`, role: 'img', 'aria-label': `Imagen ${image.id} con ${image.boxes.length} cajas anotadas` })
  svg.append(svgElement('image', { href: `/image/${encodeURIComponent(image.id)}`, width: image.width, height: image.height }))
  image.boxes.forEach(({ bbox, category_id }) => {
    const [x, y, width, height] = bbox
    const rectangle = svgElement('rect', { x, y, width, height })
    const title = svgElement('title', {})
    title.textContent = `Clase ${category_id}`
    rectangle.append(title)
    svg.append(rectangle)
  })
  $('imageStage').append(svg)
}

function move(offset) {
  if (state.saving) return
  const images = filteredImages()
  const index = images.findIndex((image) => image.id === state.current)
  const next = images[index + offset]
  if (next) {
    state.current = next.id
    render()
    $('candidates').querySelector('.current')?.scrollIntoView({ block: 'nearest' })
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
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, decision: value }),
    })
    if (!response.ok) throw new Error('No se pudo guardar la revisión')
    if (value === null) delete state.reviews[id]
    else state.reviews[id] = value
    state.current = images[index + 1]?.id ?? id
    $('saveStatus').textContent = 'Guardado'
  } catch (error) {
    $('saveStatus').textContent = 'Error al guardar'
    $('error').textContent = `${error.message} · La decisión sigue sin guardar, vuelve a intentarlo`
    $('error').hidden = false
  } finally {
    state.saving = false
    render()
    $('candidates').querySelector('.current')?.scrollIntoView({ block: 'nearest' })
  }
}

$('accept').addEventListener('click', () => review('accepted'))
$('reject').addEventListener('click', () => review('rejected'))
$('reset').addEventListener('click', () => review(null))
$('previous').addEventListener('click', () => move(-1))
$('next').addEventListener('click', () => move(1))
for (const id of ['filter', 'minimum', 'search']) {
  $(id).addEventListener('input', () => {
    if (!state.saving) render()
  })
}
$('showBoxes').addEventListener('change', () => $('imageStage').classList.toggle('boxes-hidden', !$('showBoxes').checked))
document.addEventListener('keydown', (event) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)
      || event.ctrlKey || event.metaKey || event.altKey || event.repeat) return
  const actions = { '1': () => review('accepted'), '2': () => review('rejected'), '3': () => review(null), ArrowLeft: () => move(-1), ArrowRight: () => move(1) }
  if (actions[event.key]) {
    event.preventDefault()
    actions[event.key]()
  }
})

async function init() {
  const response = await fetch('/api/candidates')
  if (!response.ok) throw new Error('No se pudieron cargar las candidatas')
  const payload = await response.json()
  state.images = payload.images
  state.reviews = payload.reviews
  render()
}
init().catch((error) => {
  $('summary').textContent = 'No se pudieron cargar las candidatas'
  $('error').textContent = error.message
  $('error').hidden = false
})
