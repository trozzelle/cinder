use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 256;
const MAX_UNIX_PATH_LEN: usize = 103;

/// Parsed Cinder HTTP endpoint (TCP or Unix domain socket).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    Tcp {
        host: String,
        port: u16,
        base_path: String,
    },
    Unix {
        socket_path: PathBuf,
        base_path: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    Connect(String),
    Timeout,
    Io(String),
    Protocol(String),
    BodyTooLarge,
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransportError::Connect(msg) => write!(f, "connection failed: {msg}"),
            TransportError::Timeout => write!(f, "request timed out"),
            TransportError::Io(msg) => write!(f, "I/O error: {msg}"),
            TransportError::Protocol(msg) => write!(f, "protocol error: {msg}"),
            TransportError::BodyTooLarge => {
                write!(f, "response body exceeds {MAX_RESPONSE_BYTES} byte cap")
            }
        }
    }
}

impl std::error::Error for TransportError {}

fn has_ctl_or_ws(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b == 0x7f)
}

fn has_ctl(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn normalize_base_path(raw: &str) -> String {
    let without_query = raw.split(['?', '#']).next().unwrap_or("");
    let trimmed = without_query.trim_end_matches('/');
    if trimmed.is_empty() {
        String::new()
    } else if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_path(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let mut c = bytes[i];
        if c == b'%' {
            if i + 2 >= bytes.len() {
                return Err("malformed percent escape in unix socket path".to_string());
            }
            let hi = hex_val(bytes[i + 1])
                .ok_or_else(|| "malformed percent escape in unix socket path".to_string())?;
            let lo = hex_val(bytes[i + 2])
                .ok_or_else(|| "malformed percent escape in unix socket path".to_string())?;
            c = (hi << 4) | lo;
            i += 2;
        }
        if c < 0x20 || c == 0x7f {
            return Err("control character in unix socket path".to_string());
        }
        out.push(c);
        i += 1;
    }
    String::from_utf8(out).map_err(|_| "unix socket path is not valid UTF-8".to_string())
}

fn validate_unix_path(path: &str) -> Result<PathBuf, String> {
    if path.is_empty() {
        return Err("empty unix socket path".to_string());
    }
    if path.len() > MAX_UNIX_PATH_LEN {
        return Err(format!(
            "unix socket path too long (max {MAX_UNIX_PATH_LEN} bytes)"
        ));
    }
    if has_ctl_or_ws(path) {
        return Err("unix socket path contains whitespace or control characters".to_string());
    }
    Ok(PathBuf::from(path))
}

impl Endpoint {
    /// Parses `http://host[:port][/prefix]`, `unix:/path`, or `http+unix://%2Fpath[/prefix]`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("endpoint URL must not be empty".to_string());
        }
        if has_ctl_or_ws(trimmed) {
            return Err("URL contains whitespace or control characters".to_string());
        }

        if let Some(unix_raw) = trimmed.strip_prefix("unix:") {
            let socket_path = validate_unix_path(unix_raw)?;
            return Ok(Endpoint::Unix {
                socket_path,
                base_path: String::new(),
            });
        }

        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("https://") {
            return Err(
                "https:// is not supported directly; use http:// over localhost, SSH tunnel, or reverse proxy"
                    .to_string(),
            );
        }

        if lower.starts_with("http+unix://") {
            let rest = &trimmed["http+unix://".len()..];
            let rest = rest.split('#').next().unwrap_or(rest);
            let (auth, path_part) = match rest.find(['/', '?']) {
                Some(idx) => (&rest[..idx], &rest[idx..]),
                None => (rest, ""),
            };
            let decoded = percent_decode_path(auth)?;
            let socket_path = validate_unix_path(&decoded)?;
            return Ok(Endpoint::Unix {
                socket_path,
                base_path: normalize_base_path(path_part),
            });
        }

        if !lower.starts_with("http://") {
            return Err(
                "unsupported URL scheme (expected http://, http+unix://, or unix:)".to_string(),
            );
        }

        let rest = &trimmed["http://".len()..];
        let rest = rest.split('#').next().unwrap_or(rest);
        let (authority, path_part) = match rest.find(['/', '?']) {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };

        if authority.contains('@') {
            return Err("userinfo is not supported in URL".to_string());
        }

        let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
            let close = inner
                .find(']')
                .ok_or_else(|| "unterminated IPv6 literal in URL".to_string())?;
            let host_part = &inner[..close];
            let tail = &inner[close + 1..];
            let port = if tail.is_empty() {
                80
            } else if let Some(port_str) = tail.strip_prefix(':') {
                parse_port(port_str)?
            } else {
                return Err("unexpected text after IPv6 literal in URL".to_string());
            };
            (host_part, port)
        } else if let Some((h, p)) = authority.split_once(':') {
            (h, parse_port(p)?)
        } else {
            (authority, 80)
        };

        if host.is_empty() {
            return Err("empty host in URL".to_string());
        }
        if host.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
            return Err("invalid character in host".to_string());
        }

        Ok(Endpoint::Tcp {
            host: host.to_string(),
            port,
            base_path: normalize_base_path(path_part),
        })
    }

    pub fn is_local(&self) -> bool {
        match self {
            Endpoint::Unix { .. } => true,
            Endpoint::Tcp { host, .. } => {
                if host.eq_ignore_ascii_case("localhost") {
                    return true;
                }
                match host.parse::<IpAddr>() {
                    Ok(IpAddr::V4(v4)) => v4.is_loopback(),
                    Ok(IpAddr::V6(v6)) => {
                        v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
                    }
                    Err(_) => false,
                }
            }
        }
    }

    pub fn display_label(&self) -> String {
        match self {
            Endpoint::Tcp {
                host,
                port,
                base_path,
            } => {
                if host.contains(':') {
                    format!("http://[{host}]:{port}{base_path}")
                } else {
                    format!("http://{host}:{port}{base_path}")
                }
            }
            Endpoint::Unix {
                socket_path,
                base_path,
            } => {
                format!("unix:{}{}", socket_path.display(), base_path)
            }
        }
    }

    fn host_header(&self) -> String {
        match self {
            Endpoint::Tcp { host, port, .. } => {
                if host.contains(':') {
                    format!("[{host}]:{port}")
                } else {
                    format!("{host}:{port}")
                }
            }
            Endpoint::Unix { .. } => "localhost".to_string(),
        }
    }

    fn request_target(&self, path_and_query: &str) -> String {
        let base = match self {
            Endpoint::Tcp { base_path, .. } | Endpoint::Unix { base_path, .. } => base_path,
        };
        if path_and_query.starts_with('/') {
            format!("{base}{path_and_query}")
        } else {
            format!("{base}/{path_and_query}")
        }
    }
}

fn parse_port(raw: &str) -> Result<u16, String> {
    if raw.is_empty() {
        return Err("empty port in URL".to_string());
    }
    let port: u16 = raw
        .parse()
        .map_err(|_| format!("invalid port '{raw}' in URL"))?;
    if port == 0 {
        return Err("port must be 1..=65535".to_string());
    }
    Ok(port)
}

/// Percent-encodes a query parameter value according to RFC 3986 unreserved characters.
pub fn percent_encode_query_value(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        let unreserved = matches!(
            b,
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~'
        );
        if unreserved {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

/// Minimal synchronous HTTP/1.1 client over TCP or AF_UNIX with zero external TLS deps.
#[derive(Debug, Clone)]
pub struct HttpClient {
    endpoint: Endpoint,
    api_key: Option<String>,
}

impl HttpClient {
    pub fn new(endpoint: Endpoint, api_key: Option<String>) -> Result<Self, String> {
        let clean_key = match api_key {
            Some(k) if !k.is_empty() => {
                if has_ctl(&k) {
                    return Err("API key contains invalid control characters".to_string());
                }
                Some(k)
            }
            _ => None,
        };
        Ok(Self {
            endpoint,
            api_key: clean_key,
        })
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub fn get(
        &self,
        path_and_query: &str,
        timeout: Duration,
    ) -> Result<HttpResponse, TransportError> {
        self.request("GET", path_and_query, None, timeout)
    }

    pub fn post_json(
        &self,
        path_and_query: &str,
        json_body: &str,
        timeout: Duration,
    ) -> Result<HttpResponse, TransportError> {
        self.request("POST", path_and_query, Some(json_body), timeout)
    }

    fn request(
        &self,
        method: &str,
        path_and_query: &str,
        json_body: Option<&str>,
        timeout: Duration,
    ) -> Result<HttpResponse, TransportError> {
        if has_ctl_or_ws(path_and_query) {
            return Err(TransportError::Protocol(
                "request path contains invalid characters".to_string(),
            ));
        }

        let target = self.endpoint.request_target(path_and_query);
        let mut raw_req = format!(
            "{method} {target} HTTP/1.1\r\nHost: {}\r\nAccept: application/json, text/plain;q=0.9, */*;q=0.8\r\nConnection: close\r\n",
            self.endpoint.host_header()
        );
        if let Some(key) = &self.api_key {
            raw_req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        if let Some(body) = json_body {
            raw_req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ));
        } else {
            raw_req.push_str("\r\n");
        }

        match &self.endpoint {
            Endpoint::Tcp { host, port, .. } => {
                let mut stream = connect_tcp(host, *port, timeout)?;
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                send_and_read(&mut stream, raw_req.as_bytes())
            }
            Endpoint::Unix { socket_path, .. } => {
                let mut stream = UnixStream::connect(socket_path).map_err(|e| {
                    TransportError::Connect(format!("{}: {e}", socket_path.display()))
                })?;
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));
                send_and_read(&mut stream, raw_req.as_bytes())
            }
        }
    }
}

fn connect_tcp(host: &str, port: u16, timeout: Duration) -> Result<TcpStream, TransportError> {
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| TransportError::Connect(format!("resolve {host}:{port}: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(TransportError::Connect(format!(
            "no addresses resolved for {host}:{port}"
        )));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(err) => last_err = Some(err),
        }
    }
    let err = last_err.expect("non-empty address list");
    if err.kind() == io::ErrorKind::TimedOut {
        Err(TransportError::Timeout)
    } else {
        Err(TransportError::Connect(format!("{host}:{port}: {err}")))
    }
}

fn map_io_err(err: io::Error) -> TransportError {
    match err.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => TransportError::Timeout,
        _ => TransportError::Io(err.to_string()),
    }
}

fn send_and_read<S: Read + Write>(
    stream: &mut S,
    request_bytes: &[u8],
) -> Result<HttpResponse, TransportError> {
    stream.write_all(request_bytes).map_err(map_io_err)?;
    stream.flush().map_err(map_io_err)?;

    let mut reader = BufReader::new(stream);
    let head = read_response_head(&mut reader)?;

    let body = if head.chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = head.content_length {
        read_exact_body(&mut reader, len)?
    } else if head.status == 204 || head.status == 304 {
        Vec::new()
    } else {
        read_until_eof(&mut reader)?
    };

    Ok(HttpResponse {
        status: head.status,
        content_type: head.content_type,
        body,
    })
}

struct ResponseHead {
    status: u16,
    content_type: String,
    content_length: Option<usize>,
    chunked: bool,
}

fn read_line_capped<R: BufRead>(
    reader: &mut R,
    remaining_header_budget: &mut usize,
    max_line_bytes: usize,
) -> Result<Option<String>, TransportError> {
    let cap = (*remaining_header_budget).min(max_line_bytes);
    let mut line = Vec::new();
    let n = reader
        .by_ref()
        .take((cap + 1) as u64)
        .read_until(b'\n', &mut line)
        .map_err(map_io_err)?;
    if n == 0 {
        return Ok(None);
    }
    if n > *remaining_header_budget {
        return Err(TransportError::Protocol(
            "HTTP response headers exceed limit".to_string(),
        ));
    }
    if n > max_line_bytes {
        return Err(TransportError::Protocol(
            "HTTP header line exceeds limit".to_string(),
        ));
    }
    *remaining_header_budget -= n;
    while matches!(line.last(), Some(b'\n' | b'\r')) {
        line.pop();
    }
    String::from_utf8(line)
        .map(Some)
        .map_err(|_| TransportError::Protocol("non-UTF-8 HTTP header line".to_string()))
}

fn read_response_head<R: BufRead>(reader: &mut R) -> Result<ResponseHead, TransportError> {
    let mut budget = MAX_HEADER_BYTES;
    let status_line = read_line_capped(reader, &mut budget, MAX_HEADER_LINE_BYTES)?
        .ok_or_else(|| TransportError::Protocol("empty HTTP response".to_string()))?;

    let mut parts = status_line.splitn(3, ' ');
    let version = parts
        .next()
        .ok_or_else(|| TransportError::Protocol("missing HTTP version".to_string()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(TransportError::Protocol(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    let code_str = parts
        .next()
        .ok_or_else(|| TransportError::Protocol("missing HTTP status code".to_string()))?;
    let status: u16 = code_str
        .parse()
        .map_err(|_| TransportError::Protocol(format!("invalid status code '{code_str}'")))?;

    let mut content_type = String::new();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;

    loop {
        let line = read_line_capped(reader, &mut budget, MAX_HEADER_LINE_BYTES)?
            .ok_or_else(|| TransportError::Protocol("truncated HTTP headers".to_string()))?;
        if line.is_empty() {
            break;
        }
        let (name, val) = line
            .split_once(':')
            .ok_or_else(|| TransportError::Protocol("malformed HTTP header".to_string()))?;
        let name_lower = name.trim().to_ascii_lowercase();
        let val_trimmed = val.trim();
        match name_lower.as_str() {
            "content-type" => {
                content_type = val_trimmed.to_string();
            }
            "content-length" => {
                let parsed: usize = val_trimmed.parse().map_err(|_| {
                    TransportError::Protocol(format!("invalid Content-Length '{val_trimmed}'"))
                })?;
                if parsed > MAX_RESPONSE_BYTES {
                    return Err(TransportError::BodyTooLarge);
                }
                content_length = Some(parsed);
            }
            "transfer-encoding"
                if val_trimmed
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("chunked")) =>
            {
                chunked = true;
            }
            _ => {}
        }
    }

    Ok(ResponseHead {
        status,
        content_type,
        content_length,
        chunked,
    })
}

fn read_exact_body<R: Read>(reader: &mut R, len: usize) -> Result<Vec<u8>, TransportError> {
    if len > MAX_RESPONSE_BYTES {
        return Err(TransportError::BodyTooLarge);
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            TransportError::Protocol("truncated HTTP body".to_string())
        } else {
            map_io_err(e)
        }
    })?;
    Ok(buf)
}

fn read_until_eof<R: Read>(reader: &mut R) -> Result<Vec<u8>, TransportError> {
    let mut body = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk).map_err(map_io_err)?;
        if n == 0 {
            break;
        }
        if body.len() + n > MAX_RESPONSE_BYTES {
            return Err(TransportError::BodyTooLarge);
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Ok(body)
}

fn read_chunk_line<R: BufRead>(reader: &mut R) -> Result<String, TransportError> {
    let mut line = Vec::new();
    let n = reader
        .by_ref()
        .take((MAX_CHUNK_LINE_BYTES + 1) as u64)
        .read_until(b'\n', &mut line)
        .map_err(map_io_err)?;
    if n == 0 {
        return Err(TransportError::Protocol(
            "unexpected EOF in chunked body".to_string(),
        ));
    }
    if n > MAX_CHUNK_LINE_BYTES {
        return Err(TransportError::Protocol(
            "chunk header too long".to_string(),
        ));
    }
    if !line.ends_with(b"\r\n") {
        return Err(TransportError::Protocol(
            "chunk line missing CRLF".to_string(),
        ));
    }
    line.truncate(line.len() - 2);
    String::from_utf8(line)
        .map_err(|_| TransportError::Protocol("non-UTF-8 chunk header".to_string()))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, TransportError> {
    let mut body = Vec::new();
    loop {
        let size_line = read_chunk_line(reader)?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| TransportError::Protocol(format!("invalid chunk size '{size_hex}'")))?;

        if chunk_len == 0 {
            let mut trailer_budget = MAX_HEADER_BYTES;
            loop {
                let Some(trailer) =
                    read_line_capped(reader, &mut trailer_budget, MAX_HEADER_LINE_BYTES)?
                else {
                    return Err(TransportError::Protocol(
                        "unexpected EOF in chunked trailers".to_string(),
                    ));
                };
                if trailer.is_empty() {
                    break;
                }
            }
            break;
        }

        if body.len().saturating_add(chunk_len) > MAX_RESPONSE_BYTES {
            return Err(TransportError::BodyTooLarge);
        }
        let start = body.len();
        body.resize(start + chunk_len, 0);
        reader.read_exact(&mut body[start..]).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                TransportError::Protocol("truncated chunk data".to_string())
            } else {
                map_io_err(e)
            }
        })?;

        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                TransportError::Protocol("missing CRLF after chunk".to_string())
            } else {
                map_io_err(e)
            }
        })?;
        if crlf != *b"\r\n" {
            return Err(TransportError::Protocol(
                "missing CRLF after chunk".to_string(),
            ));
        }
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::os::unix::net::UnixListener;
    use std::thread;

    #[test]
    fn parse_endpoints_and_rejects_bad_inputs() {
        assert_eq!(
            Endpoint::parse("http://127.0.0.1:8080").unwrap(),
            Endpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 8080,
                base_path: String::new(),
            }
        );
        assert_eq!(
            Endpoint::parse("http://localhost:9000/v0/").unwrap(),
            Endpoint::Tcp {
                host: "localhost".to_string(),
                port: 9000,
                base_path: "/v0".to_string(),
            }
        );
        assert_eq!(
            Endpoint::parse("http://[::1]:8080").unwrap(),
            Endpoint::Tcp {
                host: "::1".to_string(),
                port: 8080,
                base_path: String::new(),
            }
        );
        assert_eq!(
            Endpoint::parse("unix:/tmp/cinder.sock").unwrap(),
            Endpoint::Unix {
                socket_path: PathBuf::from("/tmp/cinder.sock"),
                base_path: String::new(),
            }
        );
        assert_eq!(
            Endpoint::parse("http+unix://%2Ftmp%2Fcinder.sock/api").unwrap(),
            Endpoint::Unix {
                socket_path: PathBuf::from("/tmp/cinder.sock"),
                base_path: "/api".to_string(),
            }
        );

        assert!(Endpoint::parse("https://example.com").is_err());
        assert!(Endpoint::parse("http://127.0.0.1:8080\r\nEvil: 1").is_err());
        assert!(Endpoint::parse("unix:/tmp/a\nb.sock").is_err());

        let ep = Endpoint::parse("http://127.0.0.1:8080").unwrap();
        assert!(HttpClient::new(ep.clone(), Some("bad\r\nkey".to_string())).is_err());
        assert!(HttpClient::new(ep, Some("good-secret".to_string())).is_ok());
    }

    #[test]
    fn endpoint_is_local_detection() {
        assert!(Endpoint::parse("http://127.0.0.1:8080").unwrap().is_local());
        assert!(Endpoint::parse("http://localhost:9000").unwrap().is_local());
        assert!(Endpoint::parse("http://[::1]:8080").unwrap().is_local());
        assert!(Endpoint::parse("unix:/tmp/x.sock").unwrap().is_local());
        assert!(!Endpoint::parse("http://192.168.1.50:8080")
            .unwrap()
            .is_local());
        assert_eq!(
            Endpoint::parse("http://[::1]:8080")
                .unwrap()
                .display_label(),
            "http://[::1]:8080"
        );
        assert_eq!(
            Endpoint::parse("unix:/tmp/x.sock").unwrap().display_label(),
            "unix:/tmp/x.sock"
        );
    }

    #[test]
    fn percent_encodes_model_ids() {
        assert_eq!(
            percent_encode_query_value("mlx-community/Qwen3-8B:fast"),
            "mlx-community%2FQwen3-8B%3Afast"
        );
    }

    fn read_http_request_raw<S: Read>(stream: &mut S) -> String {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            let n = stream.read(&mut tmp).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let header_str = String::from_utf8_lossy(&buf[..pos]);
                let cl = header_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("content-length") {
                            v.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                let total_needed = pos + 4 + cl;
                while buf.len() < total_needed {
                    let m = stream.read(&mut tmp).unwrap();
                    if m == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..m]);
                }
                break;
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn tcp_content_length_and_bearer_auth() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let req = read_http_request_raw(&mut conn);
            assert!(req.starts_with("GET /v1/status HTTP/1.1\r\n"));
            assert!(req.contains("Authorization: Bearer secret123\r\n"));
            let body = r#"{"status":"ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            conn.write_all(resp.as_bytes()).unwrap();
        });

        let ep = Endpoint::parse(&format!("http://127.0.0.1:{}", addr.port())).unwrap();
        let client = HttpClient::new(ep.clone(), Some("secret123".to_string())).unwrap();
        assert_eq!(client.endpoint(), &ep);
        let resp = client.get("/v1/status", Duration::from_secs(2)).unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.content_type, "application/json");
        assert_eq!(resp.body, br#"{"status":"ok"}"#);
        handle.join().unwrap();
    }

    #[test]
    fn tcp_chunked_decoding_and_post_json() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let req = read_http_request_raw(&mut conn);
            assert!(req.starts_with("POST /v1/models/load HTTP/1.1\r\n"));
            assert!(req.contains("Content-Type: application/json\r\n"));
            assert!(req.ends_with(r#"{"model":"qwen3"}"#));
            let resp = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: application/json\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n",
                "9\r\n",
                "{\"status\"\r\n",
                "9\r\n",
                ":\"ready\"}\r\n",
                "0\r\n",
                "X-Trailer: ignored\r\n",
                "\r\n",
            );
            conn.write_all(resp.as_bytes()).unwrap();
        });

        let ep = Endpoint::parse(&format!("http://127.0.0.1:{}", addr.port())).unwrap();
        let client = HttpClient::new(ep, None).unwrap();
        let resp = client
            .post_json(
                "/v1/models/load",
                r#"{"model":"qwen3"}"#,
                Duration::from_secs(2),
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, br#"{"status":"ready"}"#);
        handle.join().unwrap();
    }

    #[test]
    fn tcp_rejects_oversized_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let _ = read_http_request_raw(&mut conn);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                MAX_RESPONSE_BYTES + 1
            );
            let _ = conn.write_all(resp.as_bytes());
        });

        let ep = Endpoint::parse(&format!("http://127.0.0.1:{}", addr.port())).unwrap();
        let client = HttpClient::new(ep, None).unwrap();
        let err = client
            .get("/v1/status", Duration::from_secs(2))
            .unwrap_err();
        assert_eq!(err, TransportError::BodyTooLarge);
        handle.join().unwrap();
    }

    #[test]
    fn unix_socket_get_and_bearer_auth() {
        let sock_path = std::env::temp_dir().join(format!(
            "cinder-tui-transport-{}-{:?}.sock",
            std::process::id(),
            thread::current().id()
        ));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let sock_clone = sock_path.clone();
        let handle = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let req = read_http_request_raw(&mut conn);
            assert!(req.starts_with("GET /metrics HTTP/1.1\r\n"));
            assert!(req.contains("Authorization: Bearer unix-tok\r\n"));
            let body = "cinder_serve_requests_total 5\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            conn.write_all(resp.as_bytes()).unwrap();
        });

        let ep = Endpoint::parse(&format!("unix:{}", sock_clone.display())).unwrap();
        let client = HttpClient::new(ep, Some("unix-tok".to_string())).unwrap();
        let resp = client.get("/metrics", Duration::from_secs(2)).unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(
            String::from_utf8(resp.body).unwrap(),
            "cinder_serve_requests_total 5\n"
        );
        handle.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }

    struct RepeatByteReader {
        byte: u8,
        remaining: usize,
        bytes_read: usize,
    }

    impl Read for RepeatByteReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.remaining == 0 {
                return Ok(0);
            }
            let n = buf.len().min(self.remaining);
            buf[..n].fill(self.byte);
            self.remaining -= n;
            self.bytes_read += n;
            Ok(n)
        }
    }

    #[test]
    fn read_line_capped_bounds_newline_free_stream() {
        let raw = RepeatByteReader {
            byte: b'A',
            remaining: 1024 * 1024,
            bytes_read: 0,
        };
        let mut reader = BufReader::with_capacity(64, raw);
        let mut budget = MAX_HEADER_BYTES;
        let err = read_line_capped(&mut reader, &mut budget, MAX_HEADER_LINE_BYTES).unwrap_err();
        assert!(matches!(err, TransportError::Protocol(_)));
        assert!(
            reader.get_ref().bytes_read <= MAX_HEADER_LINE_BYTES + 64,
            "reader consumed too many bytes: {}",
            reader.get_ref().bytes_read
        );
    }

    #[test]
    fn read_chunk_line_bounds_newline_free_stream() {
        let raw = RepeatByteReader {
            byte: b'f',
            remaining: 1024 * 1024,
            bytes_read: 0,
        };
        let mut reader = BufReader::with_capacity(64, raw);
        let err = read_chunk_line(&mut reader).unwrap_err();
        assert!(matches!(err, TransportError::Protocol(_)));
        assert!(
            reader.get_ref().bytes_read <= MAX_CHUNK_LINE_BYTES + 64,
            "reader consumed too many bytes: {}",
            reader.get_ref().bytes_read
        );
    }

    #[test]
    fn chunked_trailers_allow_valid_lines_and_cap_total_budget() {
        let long_val = "x".repeat(512);
        let valid_payload = format!("2\r\nhi\r\n0\r\nX-Large-Trailer: {long_val}\r\n\r\n");
        let mut valid_reader = BufReader::new(valid_payload.as_bytes());
        let body = read_chunked_body(&mut valid_reader).unwrap();
        assert_eq!(body, b"hi");

        let mut oversized = String::from("2\r\nhi\r\n0\r\n");
        let trailer_line = format!("X-Pad: {}\r\n", "y".repeat(1000));
        for _ in 0..80 {
            oversized.push_str(&trailer_line);
        }
        oversized.push_str("\r\n");
        let mut bad_reader = BufReader::new(oversized.as_bytes());
        let err = read_chunked_body(&mut bad_reader).unwrap_err();
        assert!(matches!(err, TransportError::Protocol(_)));
    }
}
