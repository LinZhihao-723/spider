//! A TCP proxy between a test's database pool and `MariaDB` that records each client's commands.
//!
//! The proxy also records when each command was sent and answered, and can delay the packets of
//! either direction, hold the server's responses and cut a connection at a chosen query or command.
//! Spider's database connections are plaintext, so the proxy reads the protocol's packets: a
//! command is a client packet of sequence ID 0, and the server's answer to a command starts with a
//! packet of sequence ID 1.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::net::tcp::OwnedReadHalf;
use tokio::net::tcp::OwnedWriteHalf;
use tokio::sync::Notify;
use tokio::sync::mpsc;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::storage::DatabaseConfig;
use super::storage::db::LEAKED_TRANSACTION_CHECK_QUERY;

/// A running proxy, which stops, closing every proxied connection, when it is dropped.
pub struct DbProxy {
    port: u16,
    shared: Arc<Shared>,
    accept_task: JoinHandle<()>,
}

impl DbProxy {
    /// Starts a proxy to the database server of `upstream`.
    ///
    /// # Returns
    ///
    /// The running proxy.
    ///
    /// # Panics
    ///
    /// Panics if the proxy can't listen on a local port.
    pub async fn start(upstream: &DatabaseConfig) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("the proxy should listen on a local port");
        let port = listener
            .local_addr()
            .expect("the proxy's listener should have an address")
            .port();
        let shared = Arc::new(Shared {
            upstream_host: upstream.host.clone(),
            upstream_port: upstream.port,
            connections: Mutex::default(),
            next_command_sequence: AtomicU64::new(0),
            responses_held: watch::Sender::new(false),
            cut_query_prefix: Mutex::default(),
            cut_command: Mutex::default(),
            delays: Mutex::default(),
        });
        let accept_task = tokio::spawn(accept_connections(listener, Arc::clone(&shared)));
        Self {
            port,
            shared,
            accept_task,
        }
    }

    /// # Returns
    ///
    /// `config` with the proxy as its database server.
    #[must_use]
    pub fn config(&self, config: &DatabaseConfig) -> DatabaseConfig {
        DatabaseConfig {
            host: "127.0.0.1".to_owned(),
            port: self.port,
            ..config.clone()
        }
    }

    /// # Returns
    ///
    /// The records of every connection that the proxy accepted, in the order it accepted them.
    ///
    /// # Panics
    ///
    /// Panics if the records' mutex is poisoned.
    #[must_use]
    pub fn connections(&self) -> Vec<ConnectionRecord> {
        self.shared
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned")
            .clone()
    }

    /// # Returns
    ///
    /// The number of round trips that the clients started, on every connection.
    #[must_use]
    pub fn num_round_trips(&self) -> usize {
        self.count_commands(Command::is_round_trip)
    }

    /// # Returns
    ///
    /// The number of round trips that the clients started and the server has answered, on every
    /// connection.
    #[must_use]
    pub fn num_answered_round_trips(&self) -> usize {
        self.count_commands(|command| command.is_round_trip() && command.is_answered())
    }

    /// # Returns
    ///
    /// Whether a client waits for the server's answer to a command on a connection that it hasn't
    /// closed.
    ///
    /// # Panics
    ///
    /// Panics if the records' mutex is poisoned.
    #[must_use]
    pub fn has_unanswered_command(&self) -> bool {
        self.shared
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned")
            .iter()
            .filter(|connection| !connection.is_closed())
            .flat_map(|connection| &connection.commands)
            .any(|command| command.kind.expects_response() && !command.is_answered())
    }

    /// # Returns
    ///
    /// The number of [`ConnectionRecord::num_acquire_pings`] on every connection.
    ///
    /// # Panics
    ///
    /// Panics if the records' mutex is poisoned.
    #[must_use]
    pub fn num_acquire_pings(&self) -> usize {
        self.shared
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned")
            .iter()
            .map(ConnectionRecord::num_acquire_pings)
            .sum()
    }

    /// # Returns
    ///
    /// The number of commands of `kind` that the clients sent, on every connection.
    #[must_use]
    pub fn num_commands(&self, kind: CommandKind) -> usize {
        self.count_commands(|command| command.kind == kind)
    }

    /// # Returns
    ///
    /// The sequence that the next command that the proxy reads gets.
    #[must_use]
    pub fn next_command_sequence(&self) -> u64 {
        self.shared.next_command_sequence.load(Ordering::Relaxed)
    }

    /// # Returns
    ///
    /// The commands that a client sent on one connection from the latest query on any connection
    /// that starts with `prefix` on, in order, or an empty list if no client sent such a query.
    /// Since a transaction owns its connection until it ends, these are a transaction's commands if
    /// `prefix` starts its first query.
    ///
    /// # Panics
    ///
    /// Panics if the records' mutex is poisoned.
    #[must_use]
    pub fn commands_since_query(&self, prefix: &str) -> Vec<Command> {
        let connections = self
            .shared
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned");
        connections
            .iter()
            .filter_map(|connection| {
                let start = connection.commands.iter().rposition(|command| {
                    command
                        .query
                        .as_deref()
                        .is_some_and(|query| query.starts_with(prefix))
                })?;
                Some(&connection.commands[start..])
            })
            .max_by_key(|commands| commands.first().map(|command| command.sequence))
            .map_or_else(Vec::new, <[Command]>::to_vec)
    }

    /// Holds every response of the server from now on until [`Self::release_responses`].
    pub fn hold_responses(&self) {
        self.shared.responses_held.send_replace(true);
    }

    /// Lets the held responses of the server and every later one through.
    pub fn release_responses(&self) {
        self.shared.responses_held.send_replace(false);
    }

    /// Makes the proxy cut the next connection on which a client sends a query that starts with
    /// `prefix`: the proxy records the query, doesn't pass it on, and closes both sides of the
    /// connection, as a network failure would. Later connections and queries are proxied as before.
    /// Only the prefix selects the query, so a caller must rule out other senders of a query with
    /// the same prefix, such as a job ID reservation's open for a round's or a creation's open.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the cut's query prefix is poisoned.
    pub fn cut_connection_at_query(&self, prefix: &str) {
        *self
            .shared
            .cut_query_prefix
            .lock()
            .expect("the proxy's cut query prefix should not be poisoned") =
            Some(prefix.to_owned());
    }

    /// Makes the proxy cut the next connection on which a client sends a command of `kind`, as a
    /// network failure would, at `point`. Later connections and commands are proxied as before.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the cut's command is poisoned.
    pub fn cut_connection_at_command(&self, kind: CommandKind, point: CutPoint) {
        *self
            .shared
            .cut_command
            .lock()
            .expect("the proxy's cut command should not be poisoned") = Some((kind, point));
    }

    /// Disarms the query cut and the command cut that the test armed and that no connection has met
    /// yet.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of a cut is poisoned.
    pub fn disarm_cuts(&self) {
        *self
            .shared
            .cut_query_prefix
            .lock()
            .expect("the proxy's cut query prefix should not be poisoned") = None;
        *self
            .shared
            .cut_command
            .lock()
            .expect("the proxy's cut command should not be poisoned") = None;
    }

    /// Delays every packet that the proxy reads from now on, by `request` from a client and by
    /// `response` from the server.
    ///
    /// # Panics
    ///
    /// Panics if the delays' mutex is poisoned.
    pub fn set_delays(&self, request: Duration, response: Duration) {
        *self
            .shared
            .delays
            .lock()
            .expect("the proxy's delays should not be poisoned") = Delays { request, response };
    }

    /// # Returns
    ///
    /// The number of commands, on every connection, that `predicate` accepts.
    ///
    /// # Panics
    ///
    /// Panics if the records' mutex is poisoned.
    fn count_commands(&self, predicate: impl Fn(&Command) -> bool) -> usize {
        self.shared
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned")
            .iter()
            .flat_map(|connection| &connection.commands)
            .filter(|command| predicate(command))
            .count()
    }
}

impl Drop for DbProxy {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

/// What the proxy saw on one client connection.
#[derive(Clone, Debug, Default)]
pub struct ConnectionRecord {
    /// The commands that the client sent, in order.
    pub commands: Vec<Command>,

    /// Whether the client asked to switch the connection to TLS.
    pub has_ssl_request: bool,

    /// Whether the client closed the connection.
    pub is_closed_by_client: bool,
}

impl ConnectionRecord {
    /// # Returns
    ///
    /// Whether the client sent `COM_QUIT` or closed the connection.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.is_closed_by_client
            || self
                .commands
                .iter()
                .any(|command| command.kind == CommandKind::Quit)
    }

    /// # Returns
    ///
    /// The number of `COM_PING`s that the pool sent to check the connection before handing it out,
    /// which are on the caller's path, unlike the `COM_PING` that the pool sends in the background
    /// whenever it takes the connection back. Since sqlx pings at every release, and at an acquire
    /// only of an idle connection, which it released last, a `COM_PING` is an acquire ping exactly
    /// when the command before it is a `COM_PING`.
    #[must_use]
    pub fn num_acquire_pings(&self) -> usize {
        self.commands
            .windows(2)
            .filter(|pair| pair.iter().all(|command| command.kind == CommandKind::Ping))
            .count()
    }

    /// # Returns
    ///
    /// The number of commands that the client sent, other than `COM_QUIT`.
    #[must_use]
    pub fn num_sent_commands(&self) -> usize {
        self.commands
            .iter()
            .filter(|command| command.kind != CommandKind::Quit)
            .count()
    }
}

/// One command of a client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    /// The command's kind.
    pub kind: CommandKind,

    /// The SQL text of a [`CommandKind::Query`].
    pub query: Option<String>,

    /// The command's position among the commands of every connection, in the order the proxy read
    /// them.
    pub sequence: u64,

    /// When the proxy read the command from the client.
    pub sent_at: Instant,

    /// When the server's answer to the command reached the client, if it has.
    pub answered_at: Option<Instant>,
}

impl Command {
    /// # Returns
    ///
    /// Whether the server's answer to the command has reached the client.
    #[must_use]
    pub const fn is_answered(&self) -> bool {
        self.answered_at.is_some()
    }

    /// # Returns
    ///
    /// Whether the command is a round trip of the code that uses the connection: whether the client
    /// waits for its answer, unless it is a ping or the test-only leak check of the pool. An
    /// acquire ping is on the caller's path too; [`ConnectionRecord::num_acquire_pings`] counts it.
    #[must_use]
    pub fn is_round_trip(&self) -> bool {
        self.kind.expects_response()
            && self.kind != CommandKind::Ping
            && self.query.as_deref() != Some(LEAKED_TRANSACTION_CHECK_QUERY)
    }
}

/// Where the proxy cuts a connection at a command (see [`DbProxy::cut_connection_at_command`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutPoint {
    /// The proxy records the command, doesn't pass it on, and closes both sides of the connection.
    BeforeForwarding,

    /// The proxy passes the command on, and once the server's answer arrives, drops it and closes
    /// both sides of the connection: the server has executed the command, and the client never
    /// learns its outcome.
    AfterTheServersAnswer,
}

/// The kind of a client command, by its first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandKind {
    Quit,
    Query,
    Ping,
    StmtPrepare,
    StmtExecute,
    StmtClose,
    Other(u8),
}

impl CommandKind {
    /// # Returns
    ///
    /// Whether the server answers a command of this kind.
    #[must_use]
    pub const fn expects_response(self) -> bool {
        !matches!(self, Self::Quit | Self::StmtClose)
    }

    /// # Returns
    ///
    /// The kind of a command whose first byte is `byte`.
    const fn from_byte(byte: u8) -> Self {
        match byte {
            0x01 => Self::Quit,
            0x03 => Self::Query,
            0x0e => Self::Ping,
            0x16 => Self::StmtPrepare,
            0x17 => Self::StmtExecute,
            0x19 => Self::StmtClose,
            other => Self::Other(other),
        }
    }
}

/// The capability flag of a client's request to switch the connection to TLS.
const CLIENT_SSL: u32 = 0x0800;

/// The state that the proxy's tasks share.
struct Shared {
    upstream_host: String,
    upstream_port: u16,
    connections: Mutex<Vec<ConnectionRecord>>,
    next_command_sequence: AtomicU64,
    responses_held: watch::Sender<bool>,
    cut_query_prefix: Mutex<Option<String>>,
    cut_command: Mutex<Option<(CommandKind, CutPoint)>>,
    delays: Mutex<Delays>,
}

impl Shared {
    /// Runs `update` on the record of connection `index`.
    ///
    /// # Panics
    ///
    /// Panics if the records' mutex is poisoned.
    fn update_record(&self, index: usize, update: impl FnOnce(&mut ConnectionRecord)) {
        let mut connections = self
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned");
        if let Some(record) = connections.get_mut(index) {
            update(record);
        }
    }

    /// Takes the cut that the test armed, if `query` starts with its prefix.
    ///
    /// # Returns
    ///
    /// Whether the proxy cuts the connection at `query`.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the cut's query prefix is poisoned.
    fn take_cut(&self, query: &str) -> bool {
        let mut cut_query_prefix = self
            .cut_query_prefix
            .lock()
            .expect("the proxy's cut query prefix should not be poisoned");
        if !cut_query_prefix
            .as_deref()
            .is_some_and(|prefix| query.starts_with(prefix))
        {
            return false;
        }
        *cut_query_prefix = None;
        true
    }

    /// Takes the command cut that the test armed, if it is armed for `kind`.
    ///
    /// # Returns
    ///
    /// Where the proxy cuts the connection at a command of `kind`, or `None` if it doesn't.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the cut's command is poisoned.
    fn take_command_cut(&self, kind: CommandKind) -> Option<CutPoint> {
        let mut cut_command = self
            .cut_command
            .lock()
            .expect("the proxy's cut command should not be poisoned");
        let point = cut_command
            .filter(|(cut_kind, _)| *cut_kind == kind)
            .map(|(_, point)| point);
        if point.is_some() {
            *cut_command = None;
        }
        drop(cut_command);
        point
    }

    /// # Returns
    ///
    /// When a packet read now leaves the proxy: now plus the delay of its direction.
    ///
    /// # Panics
    ///
    /// Panics if the delays' mutex is poisoned.
    fn deadline(&self, direction: Direction) -> Instant {
        let delays = *self
            .delays
            .lock()
            .expect("the proxy's delays should not be poisoned");
        Instant::now()
            + match direction {
                Direction::Request => delays.request,
                Direction::Response => delays.response,
            }
    }
}

/// The delays of the two directions.
#[derive(Clone, Copy, Debug, Default)]
struct Delays {
    request: Duration,
    response: Duration,
}

/// A direction of the packets on a proxied connection.
#[derive(Clone, Copy, Debug)]
enum Direction {
    Request,
    Response,
}

/// A packet on its way through the proxy, with the time it may leave.
struct DelayedPacket {
    deadline: Instant,
    packet: Vec<u8>,
}

/// How a connection's pumps ask for the connection's cut.
struct RequestCut {
    /// Cuts the connection when notified.
    cut: Arc<Notify>,

    /// Whether the connection is cut when the server's next packet arrives, which the packet
    /// doesn't pass.
    cuts_at_the_next_answer: Arc<AtomicBool>,
}

/// Accepts client connections and proxies each of them, until the task is aborted, which closes
/// every proxied connection.
async fn accept_connections(listener: TcpListener, shared: Arc<Shared>) {
    let mut connection_tasks = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let Ok((client, _)) = accepted else {
                    continue;
                };
                connection_tasks.spawn(proxy_connection(client, Arc::clone(&shared)));
            }
            Some(_) = connection_tasks.join_next() => {}
        }
    }
}

/// Proxies `client`'s connection to the upstream server until both sides have closed it, or until
/// the proxy cuts it (see [`DbProxy::cut_connection_at_query`]).
async fn proxy_connection(client: TcpStream, shared: Arc<Shared>) {
    let Ok(server) =
        TcpStream::connect((shared.upstream_host.as_str(), shared.upstream_port)).await
    else {
        return;
    };
    if client.set_nodelay(true).is_err() || server.set_nodelay(true).is_err() {
        return;
    }
    let index = {
        let mut connections = shared
            .connections
            .lock()
            .expect("the proxy's records should not be poisoned");
        connections.push(ConnectionRecord::default());
        connections.len() - 1
    };
    let (client_reader, client_writer) = client.into_split();
    let (server_reader, server_writer) = server.into_split();
    let (request_sender, request_receiver) = mpsc::unbounded_channel();
    let (response_sender, response_receiver) = mpsc::unbounded_channel();
    let cut = Arc::new(Notify::new());
    let cuts_at_the_next_answer = Arc::new(AtomicBool::new(false));
    let mut pumps = JoinSet::new();
    pumps.spawn(read_requests(
        client_reader,
        request_sender,
        RequestCut {
            cut: Arc::clone(&cut),
            cuts_at_the_next_answer: Arc::clone(&cuts_at_the_next_answer),
        },
        Arc::clone(&shared),
        index,
    ));
    pumps.spawn(write_packets(server_writer, request_receiver, None));
    pumps.spawn(read_responses(
        server_reader,
        response_sender,
        RequestCut {
            cut: Arc::clone(&cut),
            cuts_at_the_next_answer,
        },
        Arc::clone(&shared),
    ));
    pumps.spawn(write_packets(
        client_writer,
        response_receiver,
        Some((shared, index)),
    ));
    tokio::select! {
        () = async { while pumps.join_next().await.is_some() {} } => {}
        () = cut.notified() => {}
    }
}

/// Reads the client's packets, records its commands, and passes the packets on. Stops at the query
/// or the command that the test cuts the connection at before forwarding, without passing it on,
/// and asks `cut` to cut the connection; passes a command that the test cuts the connection after
/// on, and arms `cut` to cut the connection at the server's answer.
async fn read_requests(
    mut client_reader: OwnedReadHalf,
    sender: mpsc::UnboundedSender<DelayedPacket>,
    cut: RequestCut,
    shared: Arc<Shared>,
    index: usize,
) {
    let mut is_first_packet = true;
    while let Some(packet) = read_packet(&mut client_reader).await {
        if is_first_packet {
            is_first_packet = false;
            let capabilities = packet
                .get(4..8)
                .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
                .map_or(0, u32::from_le_bytes);
            shared.update_record(index, |record| {
                record.has_ssl_request = capabilities & CLIENT_SSL != 0;
            });
        } else if packet.get(3) == Some(&0)
            && let Some(&command_byte) = packet.get(4)
        {
            let kind = CommandKind::from_byte(command_byte);
            let query = (kind == CommandKind::Query)
                .then(|| String::from_utf8_lossy(packet.get(5..).unwrap_or_default()).into_owned());
            let cut_point = if query.as_deref().is_some_and(|query| shared.take_cut(query)) {
                Some(CutPoint::BeforeForwarding)
            } else {
                shared.take_command_cut(kind)
            };
            let sequence = shared.next_command_sequence.fetch_add(1, Ordering::Relaxed);
            shared.update_record(index, |record| {
                record.commands.push(Command {
                    kind,
                    query,
                    sequence,
                    sent_at: Instant::now(),
                    answered_at: None,
                });
            });
            match cut_point {
                Some(CutPoint::BeforeForwarding) => {
                    cut.cut.notify_one();
                    return;
                }
                Some(CutPoint::AfterTheServersAnswer) => {
                    cut.cuts_at_the_next_answer.store(true, Ordering::SeqCst);
                }
                None => {}
            }
        }
        let deadline = shared.deadline(Direction::Request);
        if sender.send(DelayedPacket { deadline, packet }).is_err() {
            break;
        }
    }
    shared.update_record(index, |record| record.is_closed_by_client = true);
}

/// Reads the server's packets and passes them on, until `cut` is armed to cut the connection at the
/// server's next packet: then drops that packet and asks `cut` to cut the connection.
async fn read_responses(
    mut server_reader: OwnedReadHalf,
    sender: mpsc::UnboundedSender<DelayedPacket>,
    cut: RequestCut,
    shared: Arc<Shared>,
) {
    while let Some(packet) = read_packet(&mut server_reader).await {
        if cut.cuts_at_the_next_answer.load(Ordering::SeqCst) {
            cut.cut.notify_one();
            return;
        }
        let deadline = shared.deadline(Direction::Response);
        if sender.send(DelayedPacket { deadline, packet }).is_err() {
            break;
        }
    }
}

/// Writes the packets of `receiver` to `writer`, each at its deadline, until the reader of their
/// direction has stopped; then shuts `writer` down. For the server's packets (`responses` names the
/// shared state and the connection's index), waits while the responses are held, and records each
/// answer to a command when it is written.
async fn write_packets(
    mut writer: OwnedWriteHalf,
    mut receiver: mpsc::UnboundedReceiver<DelayedPacket>,
    responses: Option<(Arc<Shared>, usize)>,
) {
    let mut responses_held = responses
        .as_ref()
        .map(|(shared, _)| shared.responses_held.subscribe());
    while let Some(DelayedPacket { deadline, packet }) = receiver.recv().await {
        tokio::time::sleep_until(deadline).await;
        if let Some(responses_held) = responses_held.as_mut()
            && responses_held.wait_for(|is_held| !*is_held).await.is_err()
        {
            break;
        }
        if let Some((shared, index)) = responses.as_ref()
            && packet.get(3) == Some(&1)
        {
            shared.update_record(*index, |record| {
                if let Some(command) = record
                    .commands
                    .iter_mut()
                    .find(|command| command.kind.expects_response() && !command.is_answered())
                {
                    command.answered_at = Some(Instant::now());
                }
            });
        }
        if writer.write_all(&packet).await.is_err() {
            break;
        }
    }
    let _ = writer.shutdown().await;
}

/// Reads one protocol packet, its 4-byte header included.
///
/// # Returns
///
/// The packet, or `None` if the connection was closed or failed.
async fn read_packet(reader: &mut OwnedReadHalf) -> Option<Vec<u8>> {
    let mut header = [0_u8; 4];
    reader.read_exact(&mut header).await.ok()?;
    let payload_len = usize::try_from(u32::from_le_bytes([header[0], header[1], header[2], 0]))
        .expect("a packet's 24-bit length should fit in `usize`");
    let mut packet = vec![0_u8; 4 + payload_len];
    packet[..4].copy_from_slice(&header);
    reader.read_exact(&mut packet[4..]).await.ok()?;
    Some(packet)
}
