package com.romcloud.emu

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import org.json.JSONObject
import java.io.File
import java.util.UUID
import java.util.zip.ZipInputStream

/** Jeu de la bibliothèque : dossier `files/games/<id>/` (jeu, game.json, sauvegarde, code traduit). */
data class Game(val id: String, val title: String, val systemId: String, val dir: File, val rom: File) {
    val system: EmuSystem? get() = Systems.byId(systemId)
}

/**
 * Fichier choisi, copié dans le dossier de l'application, avant le choix de son système : [candidates],
 * les systèmes qui reconnaissent son extension (un seul : choix automatique).
 */
data class PendingImport(val file: File, val title: String, val extension: String, val candidates: List<EmuSystem>)

class GameLibrary(private val context: Context) {
    private val root = File(context.filesDir, "games").apply { mkdirs() }

    fun list(): List<Game> = root.listFiles()?.mapNotNull { read(it) }?.sortedBy { it.title.lowercase() } ?: emptyList()

    fun byId(id: String): Game? = read(File(root, id))

    private fun read(dir: File): Game? {
        val meta = File(dir, "game.json")
        if (!meta.isFile) return null
        return runCatching {
            val j = JSONObject(meta.readText())
            Game(dir.name, j.getString("title"), j.getString("system"), dir, File(dir, j.getString("rom")))
        }.getOrNull()
    }

    private fun write(game: Game) {
        val j = JSONObject().put("title", game.title).put("system", game.systemId).put("rom", game.rom.name)
        File(game.dir, "game.json").writeText(j.toString(2))
    }

    /**
     * Copie le fichier choisi ; une archive .zip est ouverte et le premier fichier d'une extension connue
     * en est extrait. Rend null si l'archive n'en contient aucun.
     */
    fun prepare(uri: Uri): PendingImport? {
        val name = displayName(uri) ?: "jeu"
        val tmp = File(context.cacheDir, "import").apply { mkdirs() }
        tmp.listFiles()?.forEach { it.delete() }
        val ext = name.substringAfterLast('.', "").lowercase()
        if (ext == "zip") {
            context.contentResolver.openInputStream(uri)?.use { input ->
                ZipInputStream(input.buffered()).use { zip ->
                    var entry = zip.nextEntry
                    // Premier fichier d'un système connu ; à défaut le premier fichier, système à choisir.
                    var fallback: PendingImport? = null
                    while (entry != null) {
                        if (!entry.isDirectory) {
                            val inner = entry.name.substringAfterLast('/')
                            val innerExt = inner.substringAfterLast('.', "").lowercase()
                            val known = innerExt in Systems.extensions
                            if (known || fallback == null) {
                                val out = File(tmp, "rom.${innerExt.ifEmpty { "bin" }}")
                                out.outputStream().use { zip.copyTo(it) }
                                val pending = PendingImport(out, inner.substringBeforeLast('.'), innerExt, Systems.forExtension(innerExt))
                                if (known) return pending
                                fallback = pending
                            }
                        }
                        entry = zip.nextEntry
                    }
                    return fallback
                }
            }
            return null
        }
        val out = File(tmp, "rom.${ext.ifEmpty { "bin" }}")
        context.contentResolver.openInputStream(uri)?.use { input -> out.outputStream().use { input.copyTo(it) } } ?: return null
        return PendingImport(out, name.substringBeforeLast('.'), ext, Systems.forExtension(ext))
    }

    /** Ajoute le jeu à la bibliothèque, pour le système [system]. */
    fun add(pending: PendingImport, system: EmuSystem): Game {
        val dir = File(root, UUID.randomUUID().toString().take(8)).apply { mkdirs() }
        val rom = File(dir, "jeu.${pending.extension.ifEmpty { "bin" }}")
        pending.file.copyTo(rom, overwrite = true)
        pending.file.delete()
        val game = Game(dir.name, pending.title, system.id, dir, rom)
        write(game)
        return game
    }

    /** Change le système d'un jeu ; le code traduit pour l'ancien est supprimé. */
    fun setSystem(game: Game, system: EmuSystem): Game {
        val g = game.copy(systemId = system.id)
        write(g)
        game.dir.listFiles()?.filter { it.name.startsWith("blocks-") }?.forEach { it.delete() }
        return g
    }

    /** Copie un fichier BIOS choisi par l'utilisateur, sous son nom en minuscules ; rend ce nom. */
    fun addBios(uri: Uri): String? {
        val name = (displayName(uri) ?: return null).lowercase().replace('/', '_')
        val out = File(biosDir(context), name)
        context.contentResolver.openInputStream(uri)?.use { input -> out.outputStream().use { input.copyTo(it) } } ?: return null
        return name
    }

    fun delete(game: Game) {
        game.dir.deleteRecursively()
    }

    private fun displayName(uri: Uri): String? =
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        } ?: uri.lastPathSegment?.substringAfterLast('/')

    companion object {
        /** Fichiers BIOS de l'utilisateur. */
        fun biosDir(context: Context) = File(context.filesDir, "bios").apply { mkdirs() }
    }
}
