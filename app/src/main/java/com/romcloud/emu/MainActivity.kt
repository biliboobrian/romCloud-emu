package com.romcloud.emu

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.SportsEsports
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        VulkanDrivers.applyEnv(this)
        Native.setBiosDir(GameLibrary.biosDir(this).absolutePath)
        val library = GameLibrary(this)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Color(0xFF9BBC0F), secondary = Color(0xFFB0305C))) {
                LibraryScreen(library) { game ->
                    startActivity(Intent(this, PlayActivity::class.java).putExtra(PlayActivity.EXTRA_GAME, game.id))
                }
            }
        }
    }
}

/** Traduction d'avance d'un jeu (à l'import, ou après un changement de système). */
private suspend fun precompile(game: Game): String = withContext(Dispatchers.Default) {
    val system = game.system ?: return@withContext "système inconnu"
    if (!system.recompiled) return@withContext "${system.name} : interprété (recompilateur à venir)"
    val h = Native.open(system.id, game.rom.absolutePath, game.dir.absolutePath, true)
    if (h == 0L) return@withContext "erreur : ${Native.lastError()}"
    val n = Native.precompile(h)
    Native.close(h)
    if (n == 0) "code traduit pendant le jeu (il est chargé en mémoire par le jeu lui-même)" else "$n blocs de code traduits"
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
private fun LibraryScreen(library: GameLibrary, play: (Game) -> Unit) {
    val scope = rememberCoroutineScope()
    var games by remember { mutableStateOf(library.list()) }
    var pending by remember { mutableStateOf<PendingImport?>(null) }
    var busy by remember { mutableStateOf<String?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var menuFor by remember { mutableStateOf<Game?>(null) }
    var changeSystemFor by remember { mutableStateOf<Game?>(null) }
    var drivers by remember { mutableStateOf(false) }

    fun refresh() {
        games = library.list()
    }

    fun addGame(p: PendingImport, system: EmuSystem) {
        pending = null
        scope.launch {
            busy = "Recompilation de ${p.title}…"
            val game = withContext(Dispatchers.IO) { library.add(p, system) }
            refresh()
            val result = precompile(game)
            busy = null
            message = "${game.title} (${system.name}) : $result"
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.isEmpty()) return@rememberLauncherForActivityResult
        scope.launch {
            busy = "Copie du jeu…"
            val p = withContext(Dispatchers.IO) { runCatching { library.prepare(uris) }.getOrNull() }
            busy = null
            when {
                p == null -> message = "Aucun jeu trouvé dans ce fichier."
                p.candidates.size == 1 -> addGame(p, p.candidates[0])
                else -> pending = p // système à choisir
            }
        }
    }

    val biosPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.isEmpty()) return@rememberLauncherForActivityResult
        scope.launch {
            val names = withContext(Dispatchers.IO) { uris.mapNotNull { runCatching { library.addBios(it) }.getOrNull() } }
            message = if (names.isEmpty()) "Aucun fichier copié." else "Fichiers BIOS ajoutés : " + names.joinToString(", ")
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("RomCloud Emu") },
                actions = {
                    TextButton(onClick = { biosPicker.launch(arrayOf("*/*")) }) { Text("BIOS") }
                    IconButton(onClick = { drivers = true }) { Icon(Icons.Default.Memory, "Pilote Vulkan") }
                },
            )
        },
        floatingActionButton = {
            ExtendedFloatingActionButton(
                onClick = { picker.launch(arrayOf("*/*")) },
                icon = { Icon(Icons.Default.Add, null) },
                text = { Text("Ajouter un jeu") },
            )
        },
    ) { inner ->
        Box(Modifier.padding(inner).fillMaxSize()) {
            if (games.isEmpty()) {
                Column(Modifier.align(Alignment.Center).padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Icon(Icons.Default.SportsEsports, null, Modifier.size(64.dp), tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.size(16.dp))
                    Text("Ajoutez un jeu : son système est reconnu d'après l'extension du fichier (" + Systems.extensions.joinToString(", ") { ".$it" } + ", ou une archive .zip).")
                    Spacer(Modifier.size(8.dp))
                    Text("Systèmes : " + Systems.all.joinToString(", ") { it.name }, color = Color.Gray)
                }
            }
            LazyColumn(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp), contentPadding = androidx.compose.foundation.layout.PaddingValues(12.dp)) {
                items(games, key = { it.id }) { game ->
                    Card(Modifier.fillMaxWidth().combinedClickable(onClick = { play(game) }, onLongClick = { menuFor = game })) {
                        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                            Box(
                                Modifier.background(MaterialTheme.colorScheme.primary, RoundedCornerShape(6.dp)).padding(horizontal = 8.dp, vertical = 4.dp),
                            ) {
                                Text(game.system?.shortName ?: "?", color = Color.Black, fontWeight = FontWeight.Bold, fontSize = 13.sp)
                            }
                            Spacer(Modifier.width(12.dp))
                            Column {
                                Text(game.title, fontWeight = FontWeight.SemiBold)
                                Text(game.system?.name ?: "Système inconnu", color = Color.Gray, fontSize = 13.sp)
                            }
                        }
                    }
                }
            }
        }
    }

    pending?.let { p ->
        SystemChoice(
            title = "Système de « ${p.title} »",
            text = if (p.candidates.isEmpty()) "Extension « .${p.extension} » non reconnue : choisissez le moteur de recompilation." else "Plusieurs systèmes lisent « .${p.extension} » : choisissez le moteur de recompilation.",
            initial = p.candidates.firstOrNull(),
            confirm = "Ajouter",
            onChoose = { addGame(p, it) },
            onDismiss = { pending = null },
        )
    }
    menuFor?.let { game ->
        AlertDialog(
            onDismissRequest = { menuFor = null },
            title = { Text(game.title) },
            text = {
                Column {
                    TextButton(onClick = {
                        menuFor = null
                        play(game)
                    }) { Text("Jouer") }
                    TextButton(onClick = {
                        menuFor = null
                        changeSystemFor = game
                    }) { Text("Moteur de recompilation (${game.system?.name ?: "?"})") }
                    TextButton(onClick = {
                        menuFor = null
                        library.delete(game)
                        refresh()
                    }) { Text("Supprimer", color = MaterialTheme.colorScheme.error) }
                }
            },
            confirmButton = { TextButton(onClick = { menuFor = null }) { Text("Fermer") } },
        )
    }
    changeSystemFor?.let { game ->
        SystemChoice(
            title = "Système de « ${game.title} »",
            text = "Moteur de recompilation du jeu. Le code traduit pour l'ancien système sera refait.",
            initial = game.system,
            confirm = "Changer",
            onChoose = { system ->
                changeSystemFor = null
                scope.launch {
                    busy = "Recompilation de ${game.title}…"
                    val g = withContext(Dispatchers.IO) { library.setSystem(game, system) }
                    refresh()
                    message = "${g.title} (${system.name}) : ${precompile(g)}"
                    busy = null
                }
            },
            onDismiss = { changeSystemFor = null },
        )
    }
    if (drivers) DriverDialog(onDismiss = { drivers = false })
    busy?.let { text ->
        AlertDialog(
            onDismissRequest = {},
            title = { Text(text) },
            text = { Row(verticalAlignment = Alignment.CenterVertically) { CircularProgressIndicator(); Spacer(Modifier.width(16.dp)); Text("Le code du jeu est traduit pour le processeur de l'appareil.") } },
            confirmButton = {},
        )
    }
    message?.let { text ->
        AlertDialog(onDismissRequest = { message = null }, text = { Text(text) }, confirmButton = { TextButton(onClick = { message = null }) { Text("OK") } })
    }
}

/** Moteur de recompilation du jeu : liste déroulante de tous les systèmes, [initial] choisi d'avance. */
@Composable
private fun SystemChoice(title: String, text: String, initial: EmuSystem?, confirm: String, onChoose: (EmuSystem) -> Unit, onDismiss: () -> Unit) {
    var chosen by remember { mutableStateOf(initial ?: Systems.all.first()) }
    var open by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = {
            Column {
                Text(text)
                Spacer(Modifier.size(12.dp))
                Box {
                    OutlinedButton(onClick = { open = true }, modifier = Modifier.fillMaxWidth()) {
                        Column(Modifier.weight(1f)) {
                            Text(chosen.name, fontWeight = FontWeight.SemiBold)
                            Text(".${chosen.extensions.joinToString(", .")}", fontSize = 12.sp, color = Color.Gray)
                        }
                        Icon(Icons.Default.ArrowDropDown, null)
                    }
                    DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
                        Systems.all.forEach { s ->
                            DropdownMenuItem(
                                text = { Text(if (s == initial) "${s.name} (reconnu)" else s.name) },
                                onClick = {
                                    chosen = s
                                    open = false
                                },
                            )
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = { onChoose(chosen) }) { Text(confirm) } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Annuler") } },
    )
}

/** Pilote Vulkan du dessin de toutes les consoles 3D : celui du système, ou un pilote importé (Turnip…). */
@Composable
private fun DriverDialog(onDismiss: () -> Unit) {
    val context = androidx.compose.ui.platform.LocalContext.current
    val scope = rememberCoroutineScope()
    var list by remember { mutableStateOf(VulkanDrivers.list(context)) }
    var chosen by remember { mutableStateOf(VulkanDrivers.selected(context)?.id) }
    var error by remember { mutableStateOf<String?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val r = withContext(Dispatchers.IO) {
                runCatching { context.contentResolver.openInputStream(uri)!!.use { VulkanDrivers.import(context, it) } }
            }
            r.onSuccess { d ->
                VulkanDrivers.select(context, d)
                chosen = d.id
                list = VulkanDrivers.list(context)
            }.onFailure { error = it.message ?: "paquet illisible" }
        }
    }
    fun choose(d: VulkanDriver?) {
        VulkanDrivers.select(context, d)
        chosen = d?.id
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Pilote Vulkan") },
        text = {
            Column {
                Text("Dessin de toutes les consoles 3D sur le processeur graphique. Un pilote importé (paquet .zip de Turnip pour Adreno) est choisi aussitôt et sert aux jeux lancés ensuite.", fontSize = 13.sp, color = Color.Gray)
                Spacer(Modifier.size(8.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(selected = chosen == null, onClick = { choose(null) })
                    Text("Pilote du système")
                }
                list.forEach { d ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        RadioButton(selected = chosen == d.id, onClick = { choose(d) })
                        Column(Modifier.weight(1f)) {
                            Text(d.name)
                            if (d.version.isNotEmpty()) Text(d.version, fontSize = 12.sp, color = Color.Gray)
                        }
                        TextButton(onClick = {
                            VulkanDrivers.delete(context, d)
                            list = VulkanDrivers.list(context)
                            chosen = VulkanDrivers.selected(context)?.id
                        }) { Text("Supprimer", color = MaterialTheme.colorScheme.error) }
                    }
                }
                error?.let { Text(it, color = MaterialTheme.colorScheme.error, fontSize = 13.sp) }
                TextButton(onClick = { picker.launch(arrayOf("application/zip", "application/octet-stream", "*/*")) }) { Text("Importer un pilote (.zip)") }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Fermer") } },
    )
}
