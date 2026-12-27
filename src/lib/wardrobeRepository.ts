import { supabase } from './supabase'
import { DEV_MOCK_MODE } from './devMockMode'
import { createDemoStore, type DemoItem, type DemoItemInput, type DemoStatus, type DemoWear } from './devMockStore'
import type { WearRow } from './insightsApi'

const demoStore = () => createDemoStore(window.localStorage)

export async function listWardrobeItems(status: DemoStatus): Promise<DemoItem[]> {
  if (DEV_MOCK_MODE) return demoStore().listItems(status)
  const { data, error } = await supabase.from('clothing_items').select('*').eq('status', status)
    .order('created_at', { ascending: false })
  if (error) throw new Error(error.message)
  return (data ?? []) as DemoItem[]
}

export async function listWearRows(since: string): Promise<WearRow[]> {
  if (DEV_MOCK_MODE) return demoStore().listWears(since)
  const { data, error } = await supabase.from('wear_log').select('item_id, worn_on').gte('worn_on', since).limit(5000)
  if (error) throw new Error(error.message)
  return data ?? []
}

export async function listWearHistory(itemId: string): Promise<DemoWear[]> {
  if (DEV_MOCK_MODE) return demoStore().listWearHistory(itemId)
  const { data, error } = await supabase.from('wear_log').select('id, item_id, worn_on').eq('item_id', itemId)
    .order('worn_on', { ascending: false })
  if (error) throw new Error(error.message)
  return (data ?? []) as DemoWear[]
}

export async function syncWearSummary(itemId: string): Promise<void> {
  if (DEV_MOCK_MODE) {
    demoStore().syncWearSummary(itemId)
    return
  }
  const { data, error } = await supabase.from('wear_log').select('worn_on').eq('item_id', itemId)
    .order('worn_on', { ascending: false })
  if (error) throw new Error(error.message)
  const { error: updateError } = await supabase.from('clothing_items')
    .update({ wear_count: data.length, last_worn_at: data[0]?.worn_on ?? null }).eq('id', itemId)
  if (updateError) throw new Error(updateError.message)
}

export async function addWear(itemId: string, wornOn: string): Promise<void> {
  if (DEV_MOCK_MODE) {
    demoStore().addWear(itemId, wornOn)
    return
  }
  const { error } = await supabase.from('wear_log').insert({ item_id: itemId, worn_on: wornOn })
  if (error) throw new Error(error.message)
}

export async function updateWear(id: string, wornOn: string): Promise<void> {
  if (DEV_MOCK_MODE) {
    demoStore().updateWear(id, wornOn)
    return
  }
  const { error } = await supabase.from('wear_log').update({ worn_on: wornOn }).eq('id', id)
  if (error) throw new Error(error.message)
}

export async function deleteWear(id: string): Promise<void> {
  if (DEV_MOCK_MODE) {
    demoStore().deleteWear(id)
    return
  }
  const { error } = await supabase.from('wear_log').delete().eq('id', id)
  if (error) throw new Error(error.message)
}

async function localPhotoDataUrl(photo: Blob): Promise<string> {
  if (typeof createImageBitmap !== 'function') {
    throw new Error('This browser cannot store photos in local demo mode.')
  }
  const image = await createImageBitmap(photo)
  try {
    const scale = Math.min(1, 640 / Math.max(image.width, image.height))
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(image.width * scale))
    canvas.height = Math.max(1, Math.round(image.height * scale))
    const context = canvas.getContext('2d')
    if (!context) throw new Error('Could not prepare the photo for local demo storage.')
    context.fillStyle = '#ffffff'
    context.fillRect(0, 0, canvas.width, canvas.height)
    context.drawImage(image, 0, 0, canvas.width, canvas.height)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.72)
    if (dataUrl.length > 1_000_000) throw new Error('Photo is too large for local demo storage. Choose a smaller image.')
    return dataUrl
  } finally {
    image.close()
  }
}

export async function saveWardrobeItem(
  input: DemoItemInput,
  photo: Blob,
  userId: string,
  extension: string,
  contentType: string,
): Promise<void> {
  if (DEV_MOCK_MODE) {
    const image_url = await localPhotoDataUrl(photo)
    demoStore().createItem({ ...input, image_url, user_id: userId })
    return
  }
  const path = `${userId}/${crypto.randomUUID()}.${extension}`
  const upload = await supabase.storage.from('wardrobe-images').upload(path, photo, { contentType })
  if (upload.error) throw new Error(upload.error.message)
  const { data } = supabase.storage.from('wardrobe-images').getPublicUrl(path)
  const { error } = await supabase.from('clothing_items').insert({ ...input, image_url: data.publicUrl })
  if (error) throw new Error(error.message)
}

export async function updateWardrobeItem(id: string, patch: Partial<DemoItemInput>): Promise<void> {
  if (DEV_MOCK_MODE) {
    demoStore().updateItem(id, patch)
    return
  }
  const { error } = await supabase.from('clothing_items').update(patch).eq('id', id)
  if (error) throw new Error(error.message)
}

export async function deleteWardrobeItem(id: string): Promise<void> {
  if (DEV_MOCK_MODE) {
    demoStore().deleteItem(id)
    return
  }
  const { error } = await supabase.from('clothing_items').delete().eq('id', id)
  if (error) throw new Error(error.message)
}

export async function removeWardrobePhoto(imageUrl: string | null | undefined): Promise<void> {
  if (DEV_MOCK_MODE) return
  const path = imageUrl?.split('/wardrobe-images/')[1]
  if (!path) return
  const { error } = await supabase.storage.from('wardrobe-images').remove([path])
  if (error) throw new Error(error.message)
}

export function resetLocalDemoData(): void {
  if (!DEV_MOCK_MODE) throw new Error('Local demo mode is not enabled.')
  demoStore().reset()
}
