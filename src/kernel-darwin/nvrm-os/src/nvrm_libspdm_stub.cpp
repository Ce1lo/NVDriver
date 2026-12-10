//
// nvrm_libspdm_stub.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include <sys/random.h>

// Confidential Computing SPDM is unused on discrete macOS GPUs; keep the C ABI stubs
// self-contained so NVRMOpen does not depend on version-specific libspdm header paths.
extern "C" {

bool libspdm_check_crypto_backend(void) { return false; }

bool libspdm_random_bytes(uint8_t *output, size_t size) {
    if (output == nullptr || size == 0) {
        return false;
    }
    read_random(output, static_cast<u_int>(size));
    return true;
}

bool libspdm_aead_gcm_prealloc(void **context) {
    if (context != nullptr) {
        *context = nullptr;
    }
    return false;
}

void libspdm_aead_free(void *context) { (void)context; }

bool libspdm_aead_aes_gcm_encrypt(const uint8_t *key,
                                  size_t key_size,
                                  const uint8_t *iv,
                                  size_t iv_size,
                                  const uint8_t *a_data,
                                  size_t a_data_size,
                                  const uint8_t *data_in,
                                  size_t data_in_size,
                                  uint8_t *tag_out,
                                  size_t tag_size,
                                  uint8_t *data_out,
                                  size_t *data_out_size) {
    (void)key;
    (void)key_size;
    (void)iv;
    (void)iv_size;
    (void)a_data;
    (void)a_data_size;
    (void)data_in;
    (void)data_in_size;
    (void)tag_out;
    (void)tag_size;
    (void)data_out;
    (void)data_out_size;
    return false;
}

bool libspdm_aead_aes_gcm_decrypt(const uint8_t *key,
                                  size_t key_size,
                                  const uint8_t *iv,
                                  size_t iv_size,
                                  const uint8_t *a_data,
                                  size_t a_data_size,
                                  const uint8_t *data_in,
                                  size_t data_in_size,
                                  const uint8_t *tag,
                                  size_t tag_size,
                                  uint8_t *data_out,
                                  size_t *data_out_size) {
    (void)key;
    (void)key_size;
    (void)iv;
    (void)iv_size;
    (void)a_data;
    (void)a_data_size;
    (void)data_in;
    (void)data_in_size;
    (void)tag;
    (void)tag_size;
    (void)data_out;
    (void)data_out_size;
    return false;
}

bool libspdm_aead_aes_gcm_encrypt_prealloc(void *context,
                                           const uint8_t *key,
                                           size_t key_size,
                                           const uint8_t *iv,
                                           size_t iv_size,
                                           const uint8_t *a_data,
                                           size_t a_data_size,
                                           const uint8_t *data_in,
                                           size_t data_in_size,
                                           uint8_t *tag_out,
                                           size_t tag_size,
                                           uint8_t *data_out,
                                           size_t *data_out_size) {
    (void)context;
    (void)key;
    (void)key_size;
    (void)iv;
    (void)iv_size;
    (void)a_data;
    (void)a_data_size;
    (void)data_in;
    (void)data_in_size;
    (void)tag_out;
    (void)tag_size;
    (void)data_out;
    (void)data_out_size;
    return false;
}

bool libspdm_aead_aes_gcm_decrypt_prealloc(void *context,
                                           const uint8_t *key,
                                           size_t key_size,
                                           const uint8_t *iv,
                                           size_t iv_size,
                                           const uint8_t *a_data,
                                           size_t a_data_size,
                                           const uint8_t *data_in,
                                           size_t data_in_size,
                                           const uint8_t *tag,
                                           size_t tag_size,
                                           uint8_t *data_out,
                                           size_t *data_out_size) {
    (void)context;
    (void)key;
    (void)key_size;
    (void)iv;
    (void)iv_size;
    (void)a_data;
    (void)a_data_size;
    (void)data_in;
    (void)data_in_size;
    (void)tag;
    (void)tag_size;
    (void)data_out;
    (void)data_out_size;
    return false;
}

void *libspdm_sha256_new(void) { return nullptr; }
void libspdm_sha256_free(void *ctx) { (void)ctx; }
bool libspdm_sha256_init(void *ctx) {
    (void)ctx;
    return false;
}
bool libspdm_sha256_duplicate(const void *ctx, void *new_ctx) {
    (void)ctx;
    (void)new_ctx;
    return false;
}
bool libspdm_sha256_update(void *ctx, const void *data, size_t data_size) {
    (void)ctx;
    (void)data;
    (void)data_size;
    return false;
}
bool libspdm_sha256_final(void *ctx, uint8_t *hash_value) {
    (void)ctx;
    (void)hash_value;
    return false;
}
bool libspdm_sha256_hash_all(const void *data, size_t data_size, uint8_t *hash_value) {
    (void)data;
    (void)data_size;
    (void)hash_value;
    return false;
}

void *libspdm_sha384_new(void) { return nullptr; }
void libspdm_sha384_free(void *ctx) { (void)ctx; }
bool libspdm_sha384_init(void *ctx) {
    (void)ctx;
    return false;
}
bool libspdm_sha384_duplicate(const void *ctx, void *new_ctx) {
    (void)ctx;
    (void)new_ctx;
    return false;
}
bool libspdm_sha384_update(void *ctx, const void *data, size_t data_size) {
    (void)ctx;
    (void)data;
    (void)data_size;
    return false;
}
bool libspdm_sha384_final(void *ctx, uint8_t *hash_value) {
    (void)ctx;
    (void)hash_value;
    return false;
}
bool libspdm_sha384_hash_all(const void *data, size_t data_size, uint8_t *hash_value) {
    (void)data;
    (void)data_size;
    (void)hash_value;
    return false;
}

void *libspdm_hmac_sha256_new(void) { return nullptr; }
void libspdm_hmac_sha256_free(void *ctx) { (void)ctx; }
bool libspdm_hmac_sha256_set_key(void *ctx, const uint8_t *key, size_t key_size) {
    (void)ctx;
    (void)key;
    (void)key_size;
    return false;
}
bool libspdm_hmac_sha256_duplicate(const void *ctx, void *new_ctx) {
    (void)ctx;
    (void)new_ctx;
    return false;
}
bool libspdm_hmac_sha256_update(void *ctx, const void *data, size_t data_size) {
    (void)ctx;
    (void)data;
    (void)data_size;
    return false;
}
bool libspdm_hmac_sha256_final(void *ctx, uint8_t *hmac_value) {
    (void)ctx;
    (void)hmac_value;
    return false;
}
bool libspdm_hmac_sha256_all(
    const void *data, size_t data_size, const uint8_t *key, size_t key_size, uint8_t *hmac_value) {
    (void)data;
    (void)data_size;
    (void)key;
    (void)key_size;
    (void)hmac_value;
    return false;
}

void *libspdm_hmac_sha384_new(void) { return nullptr; }
void libspdm_hmac_sha384_free(void *ctx) { (void)ctx; }
bool libspdm_hmac_sha384_set_key(void *ctx, const uint8_t *key, size_t key_size) {
    (void)ctx;
    (void)key;
    (void)key_size;
    return false;
}
bool libspdm_hmac_sha384_duplicate(const void *ctx, void *new_ctx) {
    (void)ctx;
    (void)new_ctx;
    return false;
}
bool libspdm_hmac_sha384_update(void *ctx, const void *data, size_t data_size) {
    (void)ctx;
    (void)data;
    (void)data_size;
    return false;
}
bool libspdm_hmac_sha384_final(void *ctx, uint8_t *hmac_value) {
    (void)ctx;
    (void)hmac_value;
    return false;
}
bool libspdm_hmac_sha384_all(
    const void *data, size_t data_size, const uint8_t *key, size_t key_size, uint8_t *hmac_value) {
    (void)data;
    (void)data_size;
    (void)key;
    (void)key_size;
    (void)hmac_value;
    return false;
}

bool libspdm_hkdf_sha256_extract(
    const uint8_t *key, size_t key_size, const uint8_t *salt, size_t salt_size, uint8_t *prk_out, size_t prk_out_size) {
    (void)key;
    (void)key_size;
    (void)salt;
    (void)salt_size;
    (void)prk_out;
    (void)prk_out_size;
    return false;
}
bool libspdm_hkdf_sha256_expand(
    const uint8_t *prk, size_t prk_size, const uint8_t *info, size_t info_size, uint8_t *out, size_t out_size) {
    (void)prk;
    (void)prk_size;
    (void)info;
    (void)info_size;
    (void)out;
    (void)out_size;
    return false;
}
bool libspdm_hkdf_sha384_extract(
    const uint8_t *key, size_t key_size, const uint8_t *salt, size_t salt_size, uint8_t *prk_out, size_t prk_out_size) {
    (void)key;
    (void)key_size;
    (void)salt;
    (void)salt_size;
    (void)prk_out;
    (void)prk_out_size;
    return false;
}
bool libspdm_hkdf_sha384_expand(
    const uint8_t *prk, size_t prk_size, const uint8_t *info, size_t info_size, uint8_t *out, size_t out_size) {
    (void)prk;
    (void)prk_size;
    (void)info;
    (void)info_size;
    (void)out;
    (void)out_size;
    return false;
}

void *libspdm_ec_new_by_nid(size_t nid) {
    (void)nid;
    return nullptr;
}
void libspdm_ec_free(void *ec_context) { (void)ec_context; }
bool libspdm_ec_generate_key(void *ec_context, uint8_t *public_key, size_t *public_key_size) {
    (void)ec_context;
    (void)public_key;
    (void)public_key_size;
    return false;
}
bool libspdm_ec_compute_key(
    void *ec_context, const uint8_t *peer_public, size_t peer_public_size, uint8_t *key, size_t *key_size) {
    (void)ec_context;
    (void)peer_public;
    (void)peer_public_size;
    (void)key;
    (void)key_size;
    return false;
}
bool libspdm_ecdsa_sign(void *ec_context,
                        size_t hash_nid,
                        const uint8_t *message_hash,
                        size_t hash_size,
                        uint8_t *signature,
                        size_t *sig_size) {
    (void)ec_context;
    (void)hash_nid;
    (void)message_hash;
    (void)hash_size;
    (void)signature;
    (void)sig_size;
    return false;
}
bool libspdm_ecdsa_verify(void *ec_context,
                          size_t hash_nid,
                          const uint8_t *message_hash,
                          size_t hash_size,
                          const uint8_t *signature,
                          size_t sig_size) {
    (void)ec_context;
    (void)hash_nid;
    (void)message_hash;
    (void)hash_size;
    (void)signature;
    (void)sig_size;
    return false;
}

void *libspdm_rsa_new(void) { return nullptr; }
void libspdm_rsa_free(void *rsa_context) { (void)rsa_context; }
bool libspdm_rsa_set_key(void *rsa_context, int key_tag, const uint8_t *big_number, size_t bn_size) {
    (void)rsa_context;
    (void)key_tag;
    (void)big_number;
    (void)bn_size;
    return false;
}
bool libspdm_rsa_pss_sign(void *rsa_context,
                          size_t hash_nid,
                          const uint8_t *message_hash,
                          size_t hash_size,
                          uint8_t *signature,
                          size_t *sig_size) {
    (void)rsa_context;
    (void)hash_nid;
    (void)message_hash;
    (void)hash_size;
    (void)signature;
    (void)sig_size;
    return false;
}
bool libspdm_rsa_pss_verify(void *rsa_context,
                            size_t hash_nid,
                            const uint8_t *message_hash,
                            size_t hash_size,
                            const uint8_t *signature,
                            size_t sig_size) {
    (void)rsa_context;
    (void)hash_nid;
    (void)message_hash;
    (void)hash_size;
    (void)signature;
    (void)sig_size;
    return false;
}

bool libspdm_encode_base64(const uint8_t *src, uint8_t *dst, size_t srclen, size_t *p_dstlen) {
    (void)src;
    (void)dst;
    (void)srclen;
    (void)p_dstlen;
    return false;
}
bool libspdm_decode_base64(const uint8_t *src, uint8_t *dst, size_t srclen, size_t *p_dstlen) {
    (void)src;
    (void)dst;
    (void)srclen;
    (void)p_dstlen;
    return false;
}
bool libspdm_asn1_get_tag(uint8_t **ptr, const uint8_t *end, size_t *length, uint32_t tag) {
    (void)ptr;
    (void)end;
    (void)length;
    (void)tag;
    return false;
}
bool libspdm_rsa_get_public_key_from_x509(const uint8_t *cert, size_t cert_size, void **rsa_context) {
    (void)cert;
    (void)cert_size;
    (void)rsa_context;
    return false;
}
bool libspdm_ec_get_public_key_from_x509(const uint8_t *cert, size_t cert_size, void **ec_context) {
    (void)cert;
    (void)cert_size;
    (void)ec_context;
    return false;
}
bool libspdm_x509_get_subject_name(const uint8_t *cert, size_t cert_size, uint8_t *cert_subject, size_t *subject_size) {
    (void)cert;
    (void)cert_size;
    (void)cert_subject;
    (void)subject_size;
    return false;
}
bool libspdm_x509_verify_cert(const uint8_t *cert, size_t cert_size, const uint8_t *ca_cert, size_t ca_cert_size) {
    (void)cert;
    (void)cert_size;
    (void)ca_cert;
    (void)ca_cert_size;
    return false;
}
bool libspdm_x509_verify_cert_chain(const uint8_t *root_cert,
                                    size_t root_cert_length,
                                    const uint8_t *cert_chain,
                                    size_t cert_chain_length) {
    (void)root_cert;
    (void)root_cert_length;
    (void)cert_chain;
    (void)cert_chain_length;
    return false;
}
bool libspdm_x509_get_cert_from_cert_chain(const uint8_t *cert_chain,
                                           size_t cert_chain_length,
                                           const int32_t cert_index,
                                           const uint8_t **cert,
                                           size_t *cert_length) {
    (void)cert_chain;
    (void)cert_chain_length;
    (void)cert_index;
    (void)cert;
    (void)cert_length;
    return false;
}
bool libspdm_x509_get_version(const uint8_t *cert, size_t cert_size, size_t *version) {
    (void)cert;
    (void)cert_size;
    (void)version;
    return false;
}
bool libspdm_x509_get_serial_number(const uint8_t *cert,
                                    size_t cert_size,
                                    uint8_t *serial_number,
                                    size_t *serial_number_size) {
    (void)cert;
    (void)cert_size;
    (void)serial_number;
    (void)serial_number_size;
    return false;
}
bool libspdm_x509_get_issuer_name(const uint8_t *cert, size_t cert_size, uint8_t *cert_issuer, size_t *issuer_size) {
    (void)cert;
    (void)cert_size;
    (void)cert_issuer;
    (void)issuer_size;
    return false;
}
bool libspdm_x509_get_signature_algorithm(const uint8_t *cert, size_t cert_size, uint8_t *oid, size_t *oid_size) {
    (void)cert;
    (void)cert_size;
    (void)oid;
    (void)oid_size;
    return false;
}
bool libspdm_x509_get_extension_data(const uint8_t *cert,
                                     size_t cert_size,
                                     const uint8_t *oid,
                                     size_t oid_size,
                                     uint8_t *extension_data,
                                     size_t *extension_data_size) {
    (void)cert;
    (void)cert_size;
    (void)oid;
    (void)oid_size;
    (void)extension_data;
    (void)extension_data_size;
    return false;
}
bool libspdm_x509_get_validity(
    const uint8_t *cert, size_t cert_size, uint8_t *from, size_t *from_size, uint8_t *to, size_t *to_size) {
    (void)cert;
    (void)cert_size;
    (void)from;
    (void)from_size;
    (void)to;
    (void)to_size;
    return false;
}
bool libspdm_x509_get_key_usage(const uint8_t *cert, size_t cert_size, size_t *usage) {
    (void)cert;
    (void)cert_size;
    (void)usage;
    return false;
}
bool libspdm_x509_get_extended_key_usage(const uint8_t *cert, size_t cert_size, uint8_t *usage, size_t *usage_size) {
    (void)cert;
    (void)cert_size;
    (void)usage;
    (void)usage_size;
    return false;
}
bool libspdm_x509_get_extended_basic_constraints(const uint8_t *cert,
                                                 size_t cert_size,
                                                 uint8_t *basic_constraints,
                                                 size_t *basic_constraints_size) {
    (void)cert;
    (void)cert_size;
    (void)basic_constraints;
    (void)basic_constraints_size;
    return false;
}
bool libspdm_x509_set_date_time(const char *date_time_str, void *date_time, size_t *date_time_size) {
    (void)date_time_str;
    (void)date_time;
    (void)date_time_size;
    return false;
}
int32_t libspdm_x509_compare_date_time(const void *date_time1, const void *date_time2) {
    (void)date_time1;
    (void)date_time2;
    return 0;
}
}
